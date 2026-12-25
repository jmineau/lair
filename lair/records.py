"""
Files, downloads and caching.

Download by FTP (:func:`ftp_download`) or with ``wget``, unzip, list the files
in a folder that match a pattern, read a KML file, and cache a function's
results in a folder of pickle files (:class:`Cacher`).
"""

import fnmatch
import functools
import hashlib
import io
import logging
import os
import pickle
import tempfile
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lair._optional import import_optional_dependency
from lair.parallel import _resolve_workers

if TYPE_CHECKING:
    from fastkml.kml import KML

logger = logging.getLogger(__name__)


def unzip(zf: str, extract_dir: str | os.PathLike | None = None):
    """
    Unzip a file into a folder.

    Parameters
    ----------
    zf : str
        Path to zip file
    extract_dir : str or os.PathLike, optional
        Folder to unzip into; by default the folder that holds the zip file.

    See Also
    --------
    wget_download : Downloads files and unzips them.

    Examples
    --------
    >>> import tempfile, zipfile
    >>> from pathlib import Path
    >>> from lair.records import unzip
    >>> folder = Path(tempfile.mkdtemp())
    >>> with zipfile.ZipFile(folder / "data.zip", "w") as z:
    ...     z.writestr("a.txt", "hello")
    >>> unzip(str(folder / "data.zip"))
    >>> (folder / "a.txt").read_text()
    'hello'
    """
    import zipfile

    with zipfile.ZipFile(zf, "r") as zip_ref:
        zip_ref.extractall(extract_dir or os.path.dirname(zf))


def list_files(
    path: str | Path = ".",
    pattern: str | None = None,
    ignore_case: bool = False,
    all_files: bool = False,
    full_names: bool = False,
    recursive: bool = False,
    followlinks: bool = False,
) -> list[str]:
    """
    Return a list of files in the specified directory that match the specified pattern.

    Parameters
    ----------
    path : str, optional
        The directory to search for files. Defaults to the current directory.
    pattern : str, optional
        The glob-style pattern to match against file names. Defaults to None, which matches all files.
    ignore_case : bool, optional
        Whether to ignore case when matching file names. Defaults to False.
    all_files : bool, optional
        Whether to include hidden files (files that start with a dot). Defaults to False.
    full_names : bool, optional
        Whether to return the full path of each file. Defaults to False.
    recursive : bool, optional
        Whether to search for files recursively in subdirectories. Defaults to False.
    followlinks : bool, optional
        Whether to follow symbolic links. Defaults to False.

    Returns
    -------
    List[str]
        A list of file names or full paths that match the specified pattern.

    See Also
    --------
    glob.glob : Matches a pattern in a path, which can hold wildcards.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from lair.records import list_files
    >>> folder = Path(tempfile.mkdtemp())
    >>> for name in ["a.nc", "b.nc", "Notes.txt", ".hidden.nc"]:
    ...     (folder / name).touch()
    >>> sorted(list_files(folder, "*.nc"))
    ['a.nc', 'b.nc']
    >>> sorted(list_files(folder, "*.TXT", ignore_case=True))
    ['Notes.txt']
    >>> sorted(list_files(folder, "*.nc", all_files=True))
    ['.hidden.nc', 'a.nc', 'b.nc']
    """
    result = []
    if recursive:
        walk = os.walk(path, followlinks=followlinks)
    else:
        # Only files, as os.walk lists: a folder is not a file
        files = [
            f for f in os.listdir(path) if not os.path.isdir(os.path.join(path, f))
        ]
        walk = [(path, None, files)]

    if ignore_case and pattern is not None:
        pattern = pattern.lower()

    for root, _, files in walk:
        for file in files:
            if all_files or not file.startswith("."):
                fn = file.lower() if ignore_case else file
                # fnmatchcase: plain fnmatch ignores case on Windows, so
                # ignore_case=False would not be case-sensitive there
                if pattern is None or fnmatch.fnmatchcase(fn, pattern):
                    if full_names:
                        result.append(os.path.abspath(os.path.join(root, file)))
                    else:
                        result.append(file)
    return result


def read_kml(path: str) -> "KML":
    """
    Read kml file from path

    Parameters
    ----------
    path : str
        The path to the KML file.

    Returns
    -------
    KML
        The KML object.

    See Also
    --------
    lair.transects : Metrics along a route, such as one read from a KML file.

    Notes
    -----
    Needs the ``formats`` extra (fastkml).

    Examples
    --------
    >>> from lair.records import read_kml
    >>> kml = read_kml("route.kml")  # doctest: +SKIP
    """
    # Optional dependency for KML file support
    import_optional_dependency("fastkml")
    from fastkml import kml

    if hasattr(kml.KML, "parse"):
        # fastkml >= 1.0: from_string/parse are classmethods returning a new KML
        return kml.KML.parse(path)

    # fastkml < 1.0: from_string fills the instance in place
    with open(path, "rb") as f:
        k = kml.KML()
        k.from_string(f.read())
    return k


def wget_download(
    urls: str | list[str],
    download_dir: str | os.PathLike,
    prefix: str | None = None,
    workers: int = 1,
    unzip: bool = True,
):
    """
    Download multiple files from given URLs using wget and extract them if they are ZIP files.

    Parameters
    ----------
    urls : str | list[str]
        List of URLs to download.
    download_dir : str or os.PathLike
        The local directory to download files to.
    prefix : str, optional
        The common prefix to use for the local directory structure. Defaults to None.
        If None, the files will be downloaded directly into the download_dir.
        If an empty string, the entire structure will be recreated.
    workers : int, optional
        Number of files downloaded at once, on threads. Defaults to 1. ``-1``
        is one for each CPU this process may use; ``0`` or a number below
        ``-1`` raises a ``ValueError``.
    unzip : bool, optional
        Whether to unzip the downloaded files if they are ZIP files. Defaults to True.

    See Also
    --------
    ftp_download : The same for an FTP server.
    unzip : Unzips one file.

    Notes
    -----
    Needs ``wget`` (and ``unzip``, to unzip) on the PATH. A URL that fails is
    logged as a warning and skipped.

    Examples
    --------
    >>> from lair.records import wget_download
    >>> wget_download(
    ...     "https://example.com/data/file.zip", "downloads"
    ... )  # doctest: +SKIP
    """
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlparse

    workers = _resolve_workers(workers)

    def download_file(url: str):
        """
        Download a file from a given URL and unzip it if it's a ZIP file.

        Parameters
        ----------
        url : str
            URL of the file to download.
        """
        # Parse the URL to extract the filename
        parsed_url = urlparse(url)

        # Get common path to append to download_dir
        if prefix is not None:
            if prefix == "":
                # Recreate the entire structure
                common = parsed_url.path.strip("/")  # Remove leading '/'
            else:
                # Get the relative strucuture from prefix
                common = os.path.relpath(parsed_url.path.strip("/"), prefix.strip("/"))
        else:
            # Drop each file into the download_dir
            common = os.path.basename(parsed_url.path)
        local_path = os.path.join(download_dir, common)

        # Ensure the output directory exists
        output_dir = os.path.dirname(local_path)
        os.makedirs(output_dir, exist_ok=True)

        logger.info("Downloading: %s to %s", url, local_path)
        try:
            # Use wget with the -O option to specify the output file
            subprocess.run(["wget", "-O", local_path, url], check=True)
        except subprocess.CalledProcessError as e:
            logger.warning("Failed to download %s: %s", url, e)
            return

        if unzip and local_path.endswith(".zip"):
            logger.info("Unzipping %s", local_path)
            subprocess.run(["unzip", "-d", output_dir, local_path], check=True)
            os.remove(local_path)

    if isinstance(urls, str):
        urls = [urls]  # a bare string would otherwise be iterated per character

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Consume the results so exceptions raised in the workers surface here
        list(executor.map(download_file, urls))


def _path_matches(path: str, pattern: str) -> bool:
    """Glob match on the full path if ``pattern`` has wildcards, else a substring match."""
    if any(char in pattern for char in "*?["):
        return fnmatch.fnmatch(path, pattern)
    return pattern in path


def ftp_download(
    host: str,
    paths: str | list[str],
    download_dir: str | os.PathLike,
    username: str = "anonymous",
    password: str = "",
    prefix: str | None = None,
    pattern: str | None = None,
    overwrite: bool = False,
):
    """
    Recursively download files from an FTP server.

    Parameters
    ----------
    host : str
        The FTP server host.
    paths : str | list[str]
        The path(s) to download from the FTP server.
    download_dir : str or os.PathLike
        The local directory to download files to.
    username : str, optional
        The username to use for the FTP server. Defaults to 'anonymous'.
    password : str, optional
        The password to use for the FTP server. Defaults to ''.
    prefix : str, optional
        The common prefix to use for the local directory structure. Defaults to None.
        With None, each path is saved under its own name in ``download_dir`` (a
        folder keeps its name and what is below it). With a prefix, the remote
        folders below the prefix are kept. With an empty string, the whole
        remote path is recreated.
    pattern : str, optional
        Only download files whose remote path matches. With wildcards (``*``,
        ``?``, ``[``) it is a glob against the full remote path (e.g.
        ``'*2015-06*.nc'``); otherwise any path containing it matches.
        Defaults to None (all files).
    overwrite : bool, optional
        Fetch every file again, even one already in ``download_dir`` with the
        size the server reports. Defaults to False.

    See Also
    --------
    wget_download : The same for URLs.
    lair.noaa.CarbonTracker.download : Calls it with NOAA's CarbonTracker folders.
    lair.noaa.GMLData.download : Calls it with NOAA GML's data folders.

    Notes
    -----
    Each file is written to ``<name>.part`` and renamed once it is whole, so a
    transfer that fails leaves nothing under the file's name. A file already in
    ``download_dir`` with the size the server reports is skipped, so running the
    download again fetches only what is missing. A server that does not report
    sizes (no ``SIZE`` command) has every file fetched again. Only the size is
    compared: a file replaced on the server by one of the same size is not
    detected unless ``overwrite=True``, which skips the check and fetches every
    file.

    Examples
    --------
    >>> from lair.records import ftp_download
    >>> ftp_download(
    ...     "ftp.gml.noaa.gov", "user/thoning/ccgcrv/ccg_filter.zip", "downloads"
    ... )  # doctest: +SKIP
    """
    import ftplib

    if username == "anonymous" and password == "":
        password = "anonymous@"

    # The with block closes the connection however the download ends (a failed
    # transfer, or a QUIT the server never answers).
    with ftplib.FTP(host) as ftp:
        ftp.login(username, password)

        if isinstance(paths, str):
            paths = [paths]  # Convert a single path to a list

        for path in paths:
            # Start in root for every path
            ftp.cwd("/")

            PATH = "/" + path.strip("/")  # path should start from root on ftp

            # Redefine download func for each path; it is called within this iteration
            def download(path, root=PATH):
                try:
                    # Try changing to the specified path
                    ftp.cwd(path)

                except ftplib.error_perm as e:
                    # 550 = not a directory (the wording varies between servers)
                    if not str(e).startswith("550"):
                        raise
                    # If it's not a directory, download the file

                    if pattern is not None and not _path_matches(path, pattern):
                        # Exit if pattern is not in path
                        logger.debug("Skipping %s - pattern does not match", path)
                        return None

                    # Get common path to append to download_dir
                    if prefix is not None:
                        if prefix == "":
                            # Recreate the entire structure
                            common = path.strip("/")  # Remove leading '/'
                        else:
                            # Get the relative strucuture from prefix
                            common = os.path.relpath(path.strip("/"), prefix.strip("/"))
                    else:
                        # Drop each PATH directory into the download_dir
                        common = os.path.relpath(path, os.path.dirname(root))

                    # Create the local directory structure
                    local = os.path.join(download_dir, common)
                    os.makedirs(os.path.dirname(local), exist_ok=True)

                    # A file already there with the size the server reports is whole:
                    # downloads are renamed into place only when complete
                    # ftplib's size() runs in ASCII mode on a session's first file, which
                    # some servers refuse with 550: switch to binary first
                    ftp.voidcmd("TYPE I")
                    try:
                        remote_size = ftp.size(path)
                    except ftplib.error_perm:  # the server has no SIZE
                        remote_size = None
                    if (
                        not overwrite
                        and remote_size is not None
                        and os.path.isfile(local)
                        and os.path.getsize(local) == remote_size
                    ):
                        logger.info("Skipping %s - already downloaded", path)
                        return "f"

                    # Write beside the final name and rename when complete, so a
                    # failed transfer never leaves a truncated file under it
                    partial = local + ".part"
                    logger.info("Downloading %s to %s", path, os.path.dirname(local))
                    try:
                        with open(partial, "wb") as local_file:
                            ftp.retrbinary(f"RETR {path}", local_file.write)
                        if (
                            remote_size is not None
                            and os.path.getsize(partial) != remote_size
                        ):
                            raise OSError(
                                f"Incomplete transfer of {path}: got "
                                f"{os.path.getsize(partial)} of {remote_size} bytes"
                            )
                        os.replace(partial, local)
                    except BaseException:
                        if os.path.exists(partial):
                            os.remove(partial)
                        raise

                    return "f"

                else:  # path is a directory
                    files = ftp.nlst()  # Get a list of files in that directory

                    for file in files:
                        # recursively download files
                        f_d = download("/".join([path, file]))

                        if f_d == "d":  # file is a directory
                            # download changed to a subdirectory
                            # restart in the above directory to be able to traverse multiple dirs
                            ftp.cwd(path)
                    return "d"

            download(PATH)


# 0x4000000: Python 3.14's "has a docstring" flag, which has no other meaning in
# 3.11 to 3.13, so a docstring edit does not change the digest in any of them.
_CO_HAS_DOCSTRING = 0x4000000


def _constant(value: Any) -> Any:
    """Plain, order-stable form of a constant in a code object."""
    if isinstance(value, types.CodeType):
        return _code_parts(value)
    if isinstance(value, tuple):
        return tuple(_constant(v) for v in value)
    if isinstance(value, frozenset):
        # a frozenset's order depends on the process's string hash seed
        return ("frozenset", sorted(repr(_constant(v)) for v in value))
    return (type(value).__name__, repr(value))


def _code_parts(code: types.CodeType, docstring: str | None = None) -> tuple:
    """
    Return what a code object does, not where it is or what its locals are called.

    Left out: file name, line numbers, the function's own name, and the names of
    local variables other than the arguments. ``docstring`` is the function's
    docstring, which is the first constant and is left out too.
    """
    consts = code.co_consts
    if docstring is not None and consts and consts[0] == docstring:
        consts = consts[1:]
    n_args = code.co_argcount + code.co_kwonlyargcount
    n_args += bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)  # *args, **kw
    return (
        code.co_code,
        code.co_exceptiontable,
        tuple(_constant(c) for c in consts),
        code.co_names,
        code.co_freevars,
        code.co_varnames[:n_args],
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags & ~_CO_HAS_DOCSTRING,
    )


def _value(value: Any, active: frozenset, data: bool = False) -> Any:
    """
    Return a default argument or closure variable as far as it decides what runs.

    A callable is its code. Numbers, strings, ``None`` and tuples of those are
    themselves. Anything else (a list, an array, a dataset) is only its type,
    because it may change while the code does not, unless ``data`` is true (a
    partial's bound arguments): then it is itself, pickled into the key.
    """
    if isinstance(value, (types.FunctionType, types.MethodType, functools.partial)):
        return _fingerprint(value, active)
    if isinstance(value, tuple):
        return tuple(_value(v, active, data) for v in value)
    if data:
        return value
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return value
    return ("type", type(value).__module__, type(value).__qualname__)


def _fingerprint(func: Any, active: frozenset = frozenset()) -> Any:
    """
    Plain data that changes when ``func``'s code changes, never raising.

    A function is its module, name, code, default arguments and closure; a
    ``functools.partial`` is its function and arguments; a bound method is its
    function and its instance (so it must be picklable); an object with a ``__call__``
    is its class's ``__call__``; anything else (a builtin, a class) is its name.
    ``active`` holds the functions being described, so that a recursive closure
    ends.
    """
    if isinstance(func, types.FunctionType):
        name = (func.__module__, func.__qualname__)
        if id(func) in active:
            return ("function", *name)
        active = active | {id(func)}
        cells = []
        for cell in func.__closure__ or ():
            try:
                cells.append(_value(cell.cell_contents, active))
            except ValueError:  # empty cell: a name not yet assigned
                cells.append(None)
        kwdefaults = sorted((func.__kwdefaults__ or {}).items())
        return (
            "function",
            *name,
            hashlib.sha256(
                repr(_code_parts(func.__code__, func.__doc__)).encode()
            ).hexdigest(),
            _value(func.__defaults__ or (), active),
            tuple((k, _value(v, active)) for k, v in kwdefaults),
            tuple(cells),
        )
    if isinstance(func, types.MethodType):
        return ("method", _fingerprint(func.__func__, active), func.__self__)
    if isinstance(func, functools.partial):
        return (
            "partial",
            _fingerprint(func.func, active),
            # data, pickled into the key like the call's arguments
            _value(func.args, active, data=True),
            tuple(
                (k, _value(v, active, data=True))
                for k, v in sorted(func.keywords.items())
            ),
        )
    kind = type(func)
    if isinstance(kind.__call__, types.FunctionType):  # an object defining __call__
        return (
            "callable",
            kind.__module__,
            kind.__qualname__,
            _fingerprint(kind.__call__, active),
        )
    name = getattr(func, "__qualname__", None) or kind.__qualname__
    return ("named", getattr(func, "__module__", None) or kind.__module__, name)


class _KeyPickler(pickle.Pickler):
    """A pickler that writes a function as its code, not its name."""

    def reducer_override(self, obj):
        if isinstance(obj, (types.FunctionType, types.MethodType)):
            return tuple, (_fingerprint(obj),)
        return NotImplemented

    def persistent_id(self, obj):
        # a set pickles in hash order, which differs between processes; the
        # pickler never gives a set to reducer_override, but does to this
        if isinstance(obj, (set, frozenset)):
            return type(obj).__name__, *sorted(obj, key=_pickled)
        return None


def _pickled(obj: Any) -> bytes:
    """Serialize ``obj`` the way a key is: functions as code, sets in order."""
    buffer = io.BytesIO()
    _KeyPickler(buffer).dump(obj)
    return buffer.getvalue()


def _cache_key(func: Callable, args: tuple, kwargs: dict) -> bytes:
    """Serialize what decides a cached result: ``func``'s code and the arguments."""
    return _pickled((_fingerprint(func), args, kwargs))


class Cacher:
    """
    A class that caches function results to a folder for future use.

    A result is stored under a key made of the function's code and the
    arguments of the call, so editing the function (or a function passed in
    the arguments) runs it again instead of returning the old result. Each
    parameter is also an attribute of the same name.

    Parameters
    ----------
    func : function
        The function to be cached.
    cache_dir : str or os.PathLike
        The folder to cache results in, made if needed. Each result is one
        file in it, ``<SHA-256 of the key>.pkl``.
    reload : bool, optional
        Whether to re-run the function instead of returning cached results.
        Each set of arguments is re-run once per Cacher, and the fresh result
        replaces the old one; every other cached result is kept. Defaults to
        False.

    Notes
    -----
    **What the key holds.** The arguments are pickled. The code of ``func``,
    and of every function in the arguments (a ``preprocess=`` function, say),
    goes in as its compiled bytecode, its constants (a unit factor of 1000
    changed to 100 is an edit), the names it uses, its default arguments and
    the functions it closes over (so a decorated function is the code of the
    function inside). A ``functools.partial`` is its function and its bound
    arguments, pickled like the arguments of the call. A bound method is its
    function and its instance, pickled like any argument, so two objects with
    different attributes do not share results and an instance that cannot be
    pickled raises an error; a set is pickled in sorted order. A comment, a
    blank line, a renamed local variable and the function's own docstring are
    not part of it: those edits keep the cached results. The key is the same in
    every process, on every run.

    **What it does not see.** The key reaches only as far as the function
    itself. An edit to a helper that the function calls, to a module-level
    value it reads, to a variable it closes over (unless that is a number, a
    string or a function), to a default argument that is not one of those (a
    list edited in place), to the state of an object with a ``__call__`` (only
    its class's ``__call__`` is in the key, so ``np.poly1d([2, 0])`` and
    ``np.poly1d([5, 0])`` share results), or to a file it reads leaves the key
    unchanged and returns the old result. Delete the cache folder, or pass
    ``reload=True``, after such an edit.

    **Many processes at once.** Each result is written to a temporary file in
    the folder and renamed into place, so a reader sees a whole result or
    none, and processes that share the folder (the tasks of a Slurm array)
    neither lose nor corrupt each other's results. Two that miss the same key
    at the same time both run the function; the last one to finish leaves its
    result.

    **An entry that cannot be read.** The key does not hold the versions of the
    libraries in a result, so an entry written before an upgrade of numpy, dask
    or xarray (or by another environment sharing the folder) may not unpickle.
    The Cacher logs a warning that names the file and the error, runs the
    function again and replaces the entry.

    **Rebuilds.** Bytecode differs between Python versions, so moving to
    another one (3.11 to 3.12) runs the function again once for each set of
    arguments; the old results stay in the folder until it is deleted.

    Examples
    --------
    >>> import tempfile
    >>> from lair.records import Cacher
    >>> def double(x):
    ...     print("running")
    ...     return 2 * x
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     cached = Cacher(double, folder)
    ...     print(cached(4))
    ...     print(cached(4))  # not run again
    running
    8
    8
    """

    def __init__(self, func: Callable, cache_dir: str | os.PathLike, reload=False):
        """Initialize a Cacher; the class docstring describes the parameters."""
        self.func = func
        self.cache_dir = Path(cache_dir)
        self.reload = reload
        self._refreshed = set()  # keys re-run by this Cacher when reload=True

    def __call__(self, *args, **kwargs):
        """
        Return the cached result, or call the function and cache its result.

        Parameters
        ----------
        args : tuple
            The arguments to be passed to the function.

        Returns
        -------
        Any
            The result of the function call.
        """
        key = _cache_key(self.func, args, kwargs)
        path = self.cache_dir / f"{hashlib.sha256(key).hexdigest()}.pkl"
        name = getattr(self.func, "__name__", type(self.func).__name__)

        if self.reload and key not in self._refreshed:
            logger.info("Forcing %s to execute", name)
        else:
            try:
                with open(path, "rb") as f:
                    result = pickle.load(f)
            except FileNotFoundError:
                pass
            except Exception as err:  # any unpickling error: the entry is stale
                logger.warning(
                    "Cache entry %s cannot be read (%s: %s); running %s again",
                    path,
                    type(err).__name__,
                    err,
                    name,
                )
            else:
                logger.debug(
                    "Returning cached result for %s with args: %s %s",
                    name,
                    args,
                    kwargs,
                )
                return result

        result = self.func(*args, **kwargs)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Write beside the target and rename: a reader never sees half a file
        fd, tmp = tempfile.mkstemp(dir=self.cache_dir, prefix=".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
        self._refreshed.add(key)
        logger.debug("Added %s %s to cache", args, kwargs)
        return result
