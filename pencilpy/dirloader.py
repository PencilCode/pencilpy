"""Port of server/dirloader.js: a listing of one directory, sorted by
modification time (newest first), with a cache for the root and share sites.

The Node original never blocks the server while a directory is read: a
rebuild runs as many parallel asynchronous stats (64 at a time), a request that
waits for a rebuild is answered with whatever has been read so far after 10
seconds, and updating one entry never waits for a rebuild.  A first version of
this port held one lock for the whole rebuild, one stat at a time, so that on a
cold network disk every listing request (the editor's user-name autocomplete)
queued behind a rebuild of 66,000 accounts for a minute or more and the proxy
answered 504.  This version keeps the Node behavior:

  * rebuild() starts (or joins) a rebuild that runs in its own thread, statting
    entries in parallel; the shared mutex is held only for short in-memory
    updates, never during file system calls.
  * a caller that waits gets the answer when the rebuild finishes, or after
    `time_limit` seconds with a partial merge of what was read so far.
  * update(name) stats one entry and never waits for a rebuild.
  * the list is replaced, never changed in place, so readers need no lock.
"""
import bisect
import concurrent.futures
import os
import stat as stat_mod
import threading
import time

from . import jsrt


def now_ms():
    return int(time.time() * 1000)


def make_thumb_path(filename):
    return jsrt.join(jsrt.dirname(filename), '.thumb/',
                     jsrt.basename(filename) + '.png')


def encode_stat(name, st, itempath, thumbs=None):
    """One directory entry as the API reports it.  `thumbs`, when given, is the
    set of file names in the directory's .thumb folder (one listing instead of
    one lookup per entry; the answer is the same)."""
    mode = st.st_mode
    modestr = ''
    if stat_mod.S_ISDIR(mode):
        modestr += 'd'
    if mode & 0o400:
        modestr += 'r'
    if mode & 0o200:
        modestr += 'w'
    if mode & 0o100:
        modestr += 'x'
    return {
        'name': name,
        'thumbnail': ((name + '.png') in thumbs if thumbs is not None
                      else os.path.exists(make_thumb_path(itempath))),
        'mode': modestr,
        'size': st.st_size,
        'mtime': st.st_mtime_ns // 1000000,
    }


def _sort_key(rec):
    # later first, then alphabetical
    return (-rec['mtime'], rec['name'])


def _newest(r1, r2):
    if not r1:
        return r2
    if not r2:
        return r1
    if r2['mtime'] > r1['mtime']:
        return r2
    return r1


# One pool for all rebuilds: stat calls wait on the file system and release the
# interpreter lock, so 64 of them in flight give the same parallelism as the
# 64 asynchronous stats of the Node server.
_POOL = None
_POOL_LOCK = threading.Lock()
BATCH_SIZE = 64
SMALL_DIR = 256                 # smaller directories are read inline, in order


def _pool():
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = concurrent.futures.ThreadPoolExecutor(
                max_workers=BATCH_SIZE, thread_name_prefix='dirstat')
        return _POOL


class _Rebuild(object):
    """One run of reading a directory.  Shared by every caller that asks for a
    rebuild while it is running."""

    def __init__(self, dl):
        self.dl = dl
        self.start = now_ms()
        self.done = threading.Event()
        self.ok = True
        self.names = None           # the directory listing, once it is known
        self.newmap = {}            # name -> record, filled in as stats finish
        self.abort = False

    def run(self):
        dl = self.dl
        try:
            try:
                names = os.listdir(dl.path)
            except OSError:
                self.ok = False
                return
            self.names = names
            todo = [n for n in names if n[0] != '.']
            # make_thumb_path(entry) is <this directory>/.thumb/<name>.png for
            # every entry, so one listing of .thumb answers all of them
            try:
                thumbs = set(os.listdir(jsrt.join(dl.path, '.thumb')))
            except OSError:
                thumbs = set()
            deadline = time.time() + dl.batch_time_limit

            def work(chunk):
                for name in chunk:
                    if self.abort or time.time() > deadline:
                        return
                    itempath = jsrt.join(dl.path, name)
                    try:
                        st = os.stat(itempath)
                    except OSError:
                        continue    # errors are treated as non-existent files
                    self.newmap[name] = encode_stat(name, st, itempath, thumbs)

            if len(todo) <= SMALL_DIR:
                work(todo)
            else:
                step = max(16, len(todo) // (BATCH_SIZE * 4))
                futures = [_pool().submit(work, todo[i:i + step])
                           for i in range(0, len(todo), step)]
                concurrent.futures.wait(futures)
            dl._merge(self)
            dl.rebuild_time = now_ms()
            dl.rebuild_ms = dl.rebuild_time - self.start
        finally:
            with dl.mutex:
                if dl.rebuilding is self:
                    dl.rebuilding = None
            self.done.set()

    def merge_partial(self):
        """What has been read so far goes into the cache (Node's mergeUpdate
        on an expired callback).  Before the directory listing exists there
        is nothing to merge."""
        if self.names is not None:
            self.dl._merge(self)


class DirLoader(object):
    def __init__(self, path):
        self.path = path
        self.list = []          # sorted by modification time, newest first
        self.map = {}
        self.rebuild_time = 0
        self.rebuild_ms = 0
        self.mutex = threading.RLock()      # short in-memory updates only
        self.rebuilding = None              # the run in progress, if any
        self.time_limit = 10.0              # a waiting caller gives up after this
        self.batch_time_limit = 10 * 60.0   # a whole rebuild gives up after this

    # ---- rebuilding ----------------------------------------------------
    def rebuild(self, wait=True):
        """Re-read the directory and refresh the cache.  Starts a rebuild, or
        joins the one in progress.  With wait=True, returns once it is done or
        after time_limit seconds (with the partial result merged in); False
        means the directory could not be read.  With wait=False, only makes
        sure a rebuild is running and returns True."""
        with self.mutex:
            job = self.rebuilding
            if job is None:
                job = self.rebuilding = _Rebuild(self)
                t = threading.Thread(target=job.run, name='dirrebuild')
                t.daemon = True
                t.start()
        if not wait:
            return True
        if not job.done.wait(self.time_limit):
            job.merge_partial()
            return True
        return job.ok

    def _merge(self, job):
        """Merge the records read so far with the current cache (a port of
        mergeUpdate), and replace list and map in one step."""
        newmap = dict(job.newmap)
        names = job.names
        with self.mutex:
            merged = {}
            last = names[-1] if names else None
            for n in names:
                latest = _newest(newmap.get(n), self.map.get(n))
                if latest:
                    merged[n] = latest
            # Do not delete records that are newer than startTime.  (The
            # original assigns through a stale loop variable: the record is
            # filed under the last directory name.  Kept as is.)
            for rec in self.list:
                if (last is not None and rec['name'] not in merged and
                        rec['mtime'] > job.start):
                    merged[last] = rec
            lst = list(merged.values())
            lst.sort(key=_sort_key)
            self.list = lst
            self.map = merged

    def age(self):
        return now_ms() - self.rebuild_time

    # ---- one entry -----------------------------------------------------
    def update(self, name):
        """Re-stat one entry and refresh it in the cache.  The file system
        call is made outside the mutex, so this never waits for a rebuild."""
        itempath = jsrt.join(self.path, name)
        obj = None
        # name may not escape this directory.
        if (itempath != self.path and
                itempath.startswith(self.path.rstrip('/') + '/')):
            try:
                obj = encode_stat(name, os.stat(itempath), itempath)
            except OSError:
                obj = None
        with self.mutex:
            self._update_object(name, obj)

    def _update_object(self, name, obj):
        old = self.map.get(name)
        if old is not None:
            if obj is not None and old['mtime'] == obj['mtime']:
                return
        elif obj is None:
            return
        # copy, change, replace: readers may be looking at the old list
        if old is not None:
            lst = [r for r in self.list if r is not old]
        else:
            lst = list(self.list)
        newmap = dict(self.map)
        if old is not None:
            del newmap[name]
        if obj is not None:
            newmap[name] = obj
            bisect.insort(lst, obj, key=_sort_key)
        self.list = lst
        self.map = newmap

    # ---- reading -------------------------------------------------------
    def read_prefix(self, prefix, count):
        """At most `count` items: an exact match first, then the most recent
        prefix matches.  count is a float (it can be NaN)."""
        lst = self.list
        mp = self.map
        result = []
        ex = 1 if prefix in mp else 0
        j = 0
        while len(result) + ex < count and j < len(lst):
            obj = lst[j]
            name = obj['name']
            if name == prefix:
                ex = 0
                result.insert(0, obj)
            elif len(name) > len(prefix) and name[:len(prefix)] == prefix:
                result.append(obj)
            j += 1
        if ex:
            result.insert(0, mp[prefix])
        return result
