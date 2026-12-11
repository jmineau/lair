"""
HRRR winds at a point.

:class:`Winds` downloads the 10 m winds of the HRRR analyses at the grid point
nearest a latitude and longitude, from the University of Utah's HRRR-Zarr
archive on Amazon S3, and rotates them to earth-relative u and v.
:doc:`/tutorials/hrrr_winds` shows it at one point. The steps it takes (build
the S3 keys of a model run, find the grid point, read and decompress its
chunk) are private functions.

The archive's documentation:
https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html
"""

import dataclasses
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from lair._optional import import_optional_dependency
from lair.air import wind_direction
from lair.clock import to_naive_utc
from lair.parallel import _resolve_workers

# Optional dependencies
boto3 = import_optional_dependency("boto3")
cartopy = import_optional_dependency("cartopy")
s3fs = import_optional_dependency("s3fs")
zarr = import_optional_dependency("zarr")  # needed by xr.open_zarr below
ncd = import_optional_dependency("numcodecs")

import cartopy.crs as ccrs  # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402

#: HRRR's Lambert conformal projection, a cartopy CRS. :class:`Winds` uses it to
#: find a longitude and latitude on the HRRR grid.
PROJECTION: ccrs.CRS = ccrs.LambertConformal(
    central_longitude=262.5,
    central_latitude=38.5,
    standard_parallels=(38.5, 38.5),
    globe=ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229),
)


@dataclasses.dataclass
class _ZarrId:
    """
    Class to store information about a HRRR analysis zarr file.

    Each parameter is also an attribute of the same name.

    Parameters
    ----------
    run_hour : dt.datetime
        run hour of the model. A naive time follows :ref:`the UTC rule
        <utc-rule>`; a tz-aware time is converted to UTC when the S3 key is
        built. It must fall on a UTC hour: the archive holds one run per hour,
        so 13:45 raises a ``ValueError`` (round it first if the nearest hour
        is what you want).
    level_type : 'sfc' | 'prs'
        vertical level
    var_level : str
        variable level
    var_name : str
        variable name

    See Also
    --------
    _generate_zarr_ids : Makes one for each time and variable.
    _create_s3_group_url : The S3 address of its group.
    _create_s3_chunk_url : The S3 address of one chunk.

    Examples
    --------
    The analysis of 12 UTC on 2024-01-15, the 10 m u wind:

    >>> import datetime as dt
    >>> from lair.hrrr import _ZarrId, _create_s3_group_url
    >>> zarr_id = _ZarrId(
    ...     run_hour=dt.datetime(2024, 1, 15, 12),
    ...     level_type="sfc",
    ...     var_level="10m_above_ground",
    ...     var_name="UGRD",
    ... )
    >>> _create_s3_group_url(zarr_id)
    'sfc/20240115/20240115_12z_anl.zarr/10m_above_ground/UGRD'
    """

    run_hour: dt.datetime
    level_type: Literal["sfc", "prs"]
    var_level: str
    var_name: str

    def __post_init__(self):
        # The S3 key keeps only the hour, so 13:45 would read the 13z run (#251)
        t = to_naive_utc(self.run_hour)
        if t != t.floor("h"):
            raise ValueError(
                f"run_hour {self.run_hour} is not on the hour: HRRR has one run "
                "per hour; round the time first (for example "
                "pd.Timestamp(t).round('h'))"
            )


def _rotate_winds(u, v, lon) -> tuple[Any, Any]:
    """
    Rotate HRRR winds from grid-relative to earth-relative components.

    On :data:`PROJECTION`'s Lambert conformal grid, grid north turns from true
    north by sin(standard parallel) times the longitude's offset from the
    central meridian. Based on https://rapidrefresh.noaa.gov/faq/HRRR.faq.html
    and https://gist.github.com/fischcheng/411d0bafe7762e6b5d7b1233b625a2bb.

    Parameters
    ----------
    u, v : array-like
        Grid-relative u and v components.
    lon : float | array-like
        Longitude of the point, in -180..180 or 0..360.

    Returns
    -------
    tuple[array-like, array-like]
        Earth-relative u and v components.
    """
    params = PROJECTION.proj4_params
    # The offset from the central meridian in -180..180, whichever convention
    # lon uses (248 or -112)
    dlon = (lon - params["lon_0"] + 180) % 360 - 180
    angle = np.sin(np.deg2rad(params["lat_1"])) * np.deg2rad(dlon)
    sin, cos = np.sin(angle), np.cos(angle)
    return cos * u + sin * v, -sin * u + cos * v


def _winds_frame(u_grid, v_grid, lon: float, times) -> pd.DataFrame:
    """
    Earth-relative 10 m winds at a point from HRRR grid-relative components.

    Parameters
    ----------
    u_grid, v_grid : array-like
        Grid-relative u and v components (m/s), one per time.
    lon : float
        Longitude of the point.
    times : list[dt.datetime]
        Valid times, used as the index in naive UTC (:ref:`the UTC rule
        <utc-rule>`).

    Returns
    -------
    pd.DataFrame
        Columns ``u``, ``v`` (earth-relative, m/s), ``ws`` (speed from u and v,
        m/s) and ``wd`` (direction, degrees).

    See Also
    --------
    Winds : Downloads the components and calls this.
    _rotate_winds : Turns grid-relative components to earth-relative.
    lair.air.wind_direction : The direction of a u and v.

    Examples
    --------
    At 97.5 W, the middle of the HRRR domain, the grid points north, so the
    components do not change. A wind blowing toward the south (v = -4) comes
    from the north (0 degrees); one blowing toward the east (u = 3), from the
    west (270):

    >>> import datetime as dt
    >>> from lair.hrrr import _winds_frame
    >>> times = [dt.datetime(2024, 1, 15, 12), dt.datetime(2024, 1, 15, 13)]
    >>> _winds_frame([0.0, 3.0], [-4.0, 0.0], lon=-97.5, times=times).round(2)
                           u    v   ws     wd
    2024-01-15 12:00:00  0.0 -4.0  4.0    0.0
    2024-01-15 13:00:00  3.0  0.0  3.0  270.0
    """
    u, v = _rotate_winds(
        np.asarray(u_grid, dtype=float), np.asarray(v_grid, dtype=float), lon
    )
    return pd.DataFrame(
        {"u": u, "v": v, "ws": np.hypot(u, v), "wd": wind_direction(u, v)},
        index=to_naive_utc(times),
    )


@dataclasses.dataclass
class Winds:
    """
    Class to download HRRR winds at a point.

    Making one downloads the winds: the 10 m u and v analyses of each hour,
    at the HRRR grid point nearest to ``lat`` and ``lon``, from the public
    HRRR-Zarr archive on Amazon S3. :doc:`/tutorials/hrrr_winds` shows it.
    Each parameter is also an attribute of the same name.

    Parameters
    ----------
    lat : float
        latitude of point
    lon : float
        longitude of point
    times : list[dt.datetime]
        Hours of the analyses to download. A naive time follows :ref:`the UTC
        rule <utc-rule>`. A tz-aware time is converted to UTC to choose the
        analysis, so 05:00 in ``America/Denver`` in January reads the 12 UTC
        analysis. Each must fall on a UTC hour; a time such as 13:45 raises a
        ``ValueError`` before any wind is downloaded.
    workers : int, default 16
        Number of S3 objects downloaded at once, on threads (also the size of
        the client's connection pool). ``1`` downloads them one at a time;
        ``-1`` is one for each CPU this process may use; ``0`` or a number
        below ``-1`` raises a ``ValueError``.

    Raises
    ------
    ValueError
        If ``lat`` and ``lon`` fall outside the HRRR domain (the contiguous
        United States and nearby areas), before any wind is downloaded.

    Attributes
    ----------
    nearest_point : xr.Dataset
        nearest point to lat, lon
    chunk_id : numpy.ndarray
        chunk id of nearest point (a 0-d array holding a string such as
        ``"4.5"``)
    zarr_ids : dict[tuple[str, str], list]
        the archive ids it read, one list per ``(var_name, var_level)`` with
        one id per time
    data : pd.DataFrame
        10 m winds: ``u``, ``v`` (earth-relative), ``ws`` (speed from u and v)
        and ``wd`` (the direction it blows from, degrees). The index is ``times`` in
        naive UTC, as in the rest of lair, whatever zone they were given in;
        :func:`~lair.clock.convert_timezones` moves it to local time.

    See Also
    --------
    lair.clock.convert_timezones : Moves the index to local time.

    Examples
    --------
    Needs the internet (the ``requests``, ``formats`` and ``geo`` extras):

    >>> import datetime as dt
    >>> from lair.hrrr import Winds
    >>> times = [dt.datetime(2024, 1, 15, 12), dt.datetime(2024, 1, 15, 13)]  # UTC
    >>> w = Winds(lat=40.766, lon=-111.848, times=times)  # doctest: +SKIP
    >>> w.data  # doctest: +SKIP
    """

    lat: float
    lon: float
    times: list[dt.datetime]
    workers: int = 16

    def __post_init__(self):
        workers = _resolve_workers(self.workers)

        # Connect to AWS servers
        fs = s3fs.S3FileSystem(anon=True)
        # One client for every request: a boto3 client is thread-safe (a
        # resource is not), and making one per request is slow. Its pool holds
        # one connection per thread (botocore's default is 10).
        s3 = boto3.client(
            service_name="s3",
            region_name="us-west-1",
            config=Config(signature_version=UNSIGNED, max_pool_connections=workers),
        )

        # Chunk Index
        chunk_index_url = "s3://hrrrzarr/grid/HRRR_chunk_index.zarr"
        self.chunk_index = xr.open_zarr(s3fs.S3Map(chunk_index_url, s3=fs))

        # Nearest Point to chunk_id
        self.nearest_point = _get_nearest_point(self.lon, self.lat, self.chunk_index)
        self.chunk_id = self.nearest_point.chunk_id.values

        # Generate zarr ids
        variables = [("UGRD", "10m_above_ground"), ("VGRD", "10m_above_ground")]
        self.zarr_ids = _generate_zarr_ids(
            times=self.times, level_type="sfc", variables=variables
        )

        # Download variables on threads; map keeps the order of the ids
        var_data = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for (var_name, _), ids in self.zarr_ids.items():
                var_data[var_name] = list(
                    pool.map(
                        lambda zarr_id: _get_value(
                            s3, zarr_id, self.chunk_id, self.nearest_point
                        ),
                        ids,
                    )
                )

        self.data = _winds_frame(
            var_data["UGRD"], var_data["VGRD"], self.lon, self.times
        )


def _create_s3_group_url(zarr_id: _ZarrId) -> str:
    """
    Create the s3 group url for a zarr id.

     - Start of the zarr array data format
     - Includes metadata such as the grid

    The archive is keyed by the UTC run hour: a naive ``run_hour`` follows
    :ref:`the UTC rule <utc-rule>`, and a tz-aware one is converted to UTC.

    Parameters
    ----------
    zarr_id : _ZarrId
        _ZarrId instance

    Returns
    -------
    str
        s3 group url

    See Also
    --------
    _create_s3_subgroup_url : The same, one level down.
    _create_s3_chunk_url : The same, down to one chunk.
    _ZarrId : What it takes.

    Examples
    --------
    The archive is keyed by the UTC hour, so 05:00 in Utah in January is the
    12 UTC run:

    >>> import datetime as dt
    >>> from zoneinfo import ZoneInfo
    >>> from lair.hrrr import _ZarrId, _create_s3_group_url
    >>> local = dt.datetime(2024, 1, 15, 5, tzinfo=ZoneInfo("America/Denver"))
    >>> zarr_id = _ZarrId(local, "sfc", "10m_above_ground", "UGRD")
    >>> _create_s3_group_url(zarr_id)
    'sfc/20240115/20240115_12z_anl.zarr/10m_above_ground/UGRD'
    """
    # strftime formats a tz-aware time in its own zone, so convert it first
    run_hour = to_naive_utc(zarr_id.run_hour)
    url = run_hour.strftime(f"{zarr_id.level_type}/%Y%m%d/%Y%m%d_%Hz_anl.zarr/")
    url += f"{zarr_id.var_level}/{zarr_id.var_name}"
    return url


def _create_s3_subgroup_url(zarr_id: _ZarrId) -> str:
    """
    Create the s3 subgroup url for a zarr id.

     - Where the actual data variable is stored
     - While subgroups are part of the zarr spec, there's not necessarily a
       good reason for the data in this case to have this extra level of nesting

    Parameters
    ----------
    zarr_id : _ZarrId
        _ZarrId instance

    Returns
    -------
    str
        s3 subgroup url

    See Also
    --------
    _create_s3_group_url : The level above.
    _create_s3_chunk_url : The level below.

    Examples
    --------
    >>> import datetime as dt
    >>> from lair.hrrr import _ZarrId, _create_s3_subgroup_url
    >>> zarr_id = _ZarrId(
    ...     dt.datetime(2024, 1, 15, 12), "sfc", "10m_above_ground", "UGRD"
    ... )
    >>> _create_s3_subgroup_url(zarr_id)
    'sfc/20240115/20240115_12z_anl.zarr/10m_above_ground/UGRD/10m_above_ground'
    """
    url = _create_s3_group_url(zarr_id)
    url += f"/{zarr_id.var_level}"
    return url


def _create_s3_chunk_url(zarr_id: _ZarrId, chunk_id) -> str:
    """
    Create the s3 chunk url for a zarr id.

     - Contains just the data for the chunk (no metadata)
     - Current APIs (zarr, xarray) don't support reading zarr data by chunks,
       so we have to write relatively low-level code to load data on this level

    Parameters
    ----------
    zarr_id : _ZarrId
        _ZarrId instance
    chunk_id : str
        Name of the chunk's object in the zarr group, for example ``"4.5"``.
        It is the ``chunk_id`` of a point in the HRRR chunk index (see
        ``_get_nearest_point``).

    Returns
    -------
    str
        s3 chunk url

    See Also
    --------
    _create_s3_subgroup_url : The level above.
    _get_value : Reads the chunk this names.
    _get_nearest_point : Gives the ``chunk_id`` of a point.

    Examples
    --------
    >>> import datetime as dt
    >>> from lair.hrrr import _ZarrId, _create_s3_chunk_url
    >>> zarr_id = _ZarrId(
    ...     dt.datetime(2024, 1, 15, 12), "sfc", "10m_above_ground", "UGRD"
    ... )
    >>> _create_s3_chunk_url(zarr_id, "4.5")
    'sfc/20240115/20240115_12z_anl.zarr/10m_above_ground/UGRD/10m_above_ground/UGRD/4.5'
    """
    url = _create_s3_subgroup_url(zarr_id)
    url += f"/{zarr_id.var_name}/{chunk_id}"
    return url


def _get_nearest_point(
    longitude: float, latitude: float, chunk_index: xr.Dataset
) -> xr.Dataset:
    """
    Get the nearest point to a given latitude and longitude.

    Parameters
    ----------
    longitude : float
        longitude of point
    latitude : float
        latitude of point
    chunk_index : xr.Dataset
        chunk index dataset

    Returns
    -------
    xr.Dataset
        nearest point

    Raises
    ------
    ValueError
        If the point is more than half a grid cell outside the chunk index
        (HRRR covers the contiguous United States and nearby areas, not the
        whole globe).

    See Also
    --------
    _create_s3_chunk_url : Takes the ``chunk_id`` of the point it returns.
    Winds : Calls it for the point you give.
    PROJECTION : The projection it uses.

    Examples
    --------
    The chunk index is a Zarr dataset in the HRRR archive (needs the internet):

    >>> import s3fs
    >>> import xarray as xr
    >>> from lair.hrrr import _get_nearest_point
    >>> fs = s3fs.S3FileSystem(anon=True)
    >>> index = xr.open_zarr(
    ...     s3fs.S3Map("s3://hrrrzarr/grid/HRRR_chunk_index.zarr", s3=fs)
    ... )  # doctest: +SKIP
    >>> point = _get_nearest_point(-111.848, 40.766, index)  # doctest: +SKIP
    >>> str(point.chunk_id.values)  # doctest: +SKIP
    """
    x, y = PROJECTION.transform_point(longitude, latitude, ccrs.PlateCarree())
    for name, value in (("x", x), ("y", y)):
        coord = chunk_index[name].values
        half_cell = abs(coord[1] - coord[0]) / 2
        if not coord.min() - half_cell <= value <= coord.max() + half_cell:
            raise ValueError(
                f"Point (lon={longitude}, lat={latitude}) is outside the HRRR domain"
            )
    return chunk_index.sel(x=x, y=y, method="nearest")


def _retrieve_object(s3, s3_url: str):
    """
    Retrieve object from s3.

    Parameters
    ----------
    s3 : boto3 client
        An S3 client (``boto3.client("s3")``, safe to share between threads).
    s3_url : str
        s3 url

    Returns
    -------
    bytes
        compressed object data

    See Also
    --------
    _decompress_chunk : Turns the bytes into an array.
    _get_value : Does both, and picks the point out of the chunk.

    Examples
    --------
    Needs the internet:

    >>> import boto3
    >>> from botocore import UNSIGNED
    >>> from botocore.config import Config
    >>> from lair.hrrr import _retrieve_object
    >>> s3 = boto3.client(
    ...     "s3", region_name="us-west-1", config=Config(signature_version=UNSIGNED)
    ... )  # doctest: +SKIP
    >>> key = "sfc/20240115/20240115_12z_anl.zarr/10m_above_ground/UGRD/10m_above_ground/UGRD/4.5"
    >>> data = _retrieve_object(s3, key)  # doctest: +SKIP
    """
    return s3.get_object(Bucket="hrrrzarr", Key=s3_url)["Body"].read()


def _generate_zarr_ids(
    times: list[dt.datetime],
    level_type: Literal["sfc", "prs"],
    variables: list[tuple[str, str]],
):
    """
    Generate _ZarrId instance for multiple times and variables

    Parameters
    ----------
    times : [dt.datetime]
        list of datetime objects with hour specified. Naive times follow
        :ref:`the UTC rule <utc-rule>`; tz-aware times are converted to UTC when
        the S3 keys are built.
    level_type : str
        veritical level
    variables : [(str, str)]
        list of tuples: (var_name, var_level)

    Returns
    -------
    ids : [_ZarrId]
        dictionary of zarr ids with var as key

    See Also
    --------
    _ZarrId : What it makes.
    Winds : Calls it for the 10 m u and v.

    Examples
    --------
    Two hours of the 10 m u wind: one key per variable, with a list of one
    ``_ZarrId`` per time:

    >>> import datetime as dt
    >>> from lair.hrrr import _generate_zarr_ids
    >>> times = [dt.datetime(2024, 1, 15, 12), dt.datetime(2024, 1, 15, 13)]
    >>> ids = _generate_zarr_ids(times, "sfc", [("UGRD", "10m_above_ground")])
    >>> list(ids)
    [('UGRD', '10m_above_ground')]
    >>> [z.run_hour.hour for z in ids[("UGRD", "10m_above_ground")]]
    [12, 13]
    """
    ids = {}

    for var in variables:
        ids[var] = []
        for time in times:
            ID = _ZarrId(
                run_hour=time,
                level_type=level_type,
                var_name=var[0],
                var_level=var[1],
            )
            ids[var].append(ID)

    return ids


def _decompress_chunk(compressed_data: bytes):
    """
    Decompress s3 chunk data.

    Parameters
    ----------
    compressed_data : bytes
        compressed data

    Returns
    -------
    np.array
        decompressed chunk

    See Also
    --------
    _retrieve_object : Gets the bytes it takes.
    _get_value : Does both, and picks the point out of the chunk.

    Examples
    --------
    An analysis chunk is 150 by 150 half-precision numbers; here, a made-up one:

    >>> import numcodecs
    >>> import numpy as np
    >>> from lair.hrrr import _decompress_chunk
    >>> raw = np.arange(150 * 150, dtype="<f2").tobytes()
    >>> chunk = _decompress_chunk(bytes(numcodecs.blosc.compress(raw, b"zstd", 5)))
    >>> chunk.shape, chunk[0, :3]
    ((150, 150), array([0., 1., 2.], dtype=float16))
    """
    buffer = ncd.blosc.decompress(compressed_data)

    return np.frombuffer(buffer, dtype="<f2").reshape(150, 150)


def _get_value(s3, zarr_id: _ZarrId, chunk_id, nearest_point: xr.Dataset):
    """
    Get an array of values from am s3 zarr chunk.

    Parameters
    ----------
    s3 : boto3 client
        As in :func:`_retrieve_object`.
    zarr_id : _ZarrId
        _ZarrId instance
    chunk_id : str
        Chunk id, for example ``"4.5"``.
    nearest_point : xr.Dataset
        nearest point

    Returns
    -------
    np.array
        array of values

    See Also
    --------
    _retrieve_object : Gets the chunk's bytes.
    _decompress_chunk : Turns them into an array.
    _get_nearest_point : Gives the ``chunk_id`` and ``nearest_point``.

    Examples
    --------
    ``Winds`` does this for the 10 m u and v. For one hour of u at the nearest
    point (needs the internet; ``s3`` and ``point`` are as in
    :func:`_retrieve_object` and :func:`_get_nearest_point`):

    >>> import datetime as dt
    >>> from lair.hrrr import _ZarrId, _get_value
    >>> zarr_id = _ZarrId(
    ...     dt.datetime(2024, 1, 15, 12), "sfc", "10m_above_ground", "UGRD"
    ... )
    >>> u = _get_value(s3, zarr_id, point.chunk_id.values, point)  # doctest: +SKIP
    """
    compressed_data = _retrieve_object(s3, _create_s3_chunk_url(zarr_id, chunk_id))
    chunk_data = _decompress_chunk(compressed_data)
    return chunk_data[nearest_point.in_chunk_y.values, nearest_point.in_chunk_x.values]
