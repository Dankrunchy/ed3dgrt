from __future__ import annotations
import warnings
from functools import wraps
from copy import deepcopy
import time
import matplotlib.pyplot as plt
import numpy as np

from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes

from arguments import TRACK_TIMES

class TimeTracker:
    """
    Simple Singleton class that can be called at different locations in the code
    to create a final summary over the execution time.
    
    If times shall not be tracked, before importing anything else call
    ```python
    from arguments import DO_NO_TRACK
    DO_NOT_TRACK()
    ```
    
    Otherwise the classes will be compiled before reading in this value
    """
    # unique object type
    class ALL:
        pass

    # TIME_TRACKER: TimeTracker = None
    _TRACKED_SEGMENTS: dict[str, list[int]] = {}
    _CURRENTLY_TRACKED: dict[str, bool]     = {}

    # special sign that will force all currently open tracks to be stopped (in case of Exception)
    ALL_TRACKS = ALL
    
    def __new__(cls):
        """No initialization required"""
        pass
    
    if TRACK_TIMES:
        @classmethod
        def track(cls, func: Callable) -> Callable:
            """tracks the time of an entire function. This decorator is not intended 
            to be used on recursive functions directly and WILL lead to unwanted results!  
            Instead create a bootstrap function, e.g.:
            ```python
            def _recursive():
                ... # logic
                return _recursive()
            
            @TimeTracker.track
            def tracked_recursive():
                # starts tracking here
                ...
                return_value = _recursive()
                ...
                return return_value
                # stops tracking here
            ```

            Args:
                func (Callable): A function whose time is to be tracked

            Returns:
                Callable: tracked function
            """
            @wraps(func)
            def _inner(*args, **kwargs):
                cls.start_tracking(func.__name__)
                result = func(*args, **kwargs)
                cls.stop_tracking(func.__name__)
                return result
            
            return _inner
    else:
        @classmethod
        def track(cls, func: Callable) -> Callable:
            """Don't track, return unmodified function"""
            @wraps(func)
            def _inner(*args, **kwargs):
                return func(*args, **kwargs)
            
            return _inner
    
    if TRACK_TIMES:
        @classmethod
        def start_tracking(cls, segment: str) -> None:
            """start tracking a new call of a segment.
            Using `start_tracking` on the same segment twice without `stop_tracking`
            will overwrite the previous time.

            Args:
                segment_name (str): custom name of segment
            """
            times: list[int] = cls._TRACKED_SEGMENTS.get( segment, [] )
            if cls._CURRENTLY_TRACKED.get(segment):
                # overwrite previous time segment
                times[-1] = time.time_ns()
            else:
                # new time segment
                times.append( time.time_ns() )
            cls._TRACKED_SEGMENTS[ segment ]  = times
            cls._CURRENTLY_TRACKED[ segment ] = True
    else:
        @classmethod
        def start_tracking(cls, segment: str) -> None:
            """dont't track a new call of a segment."""
            return
        
    if TRACK_TIMES:
        @classmethod
        def stop_tracking(cls, segment: str|ALL) -> None:
            """stop tracking a call of a segment.
            Using `stop_tracking` on the same segment twice without `start_tracking`
            is ignored but raises a warning.
            
            Use `stop_tracking(TimeTracker.ALL_TRACKS)` to disregard all currently 
            open segments. This is intended to be used when a segment can not be closed
            properly due to some unforseen reason (Exception).

            Args:
                segment_name (str|ALL):  custom name of segment or special sign TimeTracker.ALL_TRACKS
            """
            if segment == cls.ALL:
                # Exception was raised, abort all currently open tracks
                for seg in cls._TRACKED_SEGMENTS.keys():
                    if cls._CURRENTLY_TRACKED[seg]:
                        del cls._TRACKED_SEGMENTS[seg][-1]
                        cls._CURRENTLY_TRACKED[ seg ] = False
            else:
                times: list[int] = cls._TRACKED_SEGMENTS.get( segment )
                
                if times is None:
                    raise NameError(f"Segment '{segment}' has not been tracked so far!")
                
                if cls._CURRENTLY_TRACKED[ segment ]:
                    times[-1] = ( time.time_ns() - times[-1] )
                    cls._CURRENTLY_TRACKED[ segment ] = False
                else:
                    warnings.simplefilter('always', RuntimeWarning)  # turn off filter
                    warnings.warn(f"'stop_tracking' called twice in a row without 'start_tracking' for segment '{segment}'",
                                  category=RuntimeWarning,
                                  stacklevel=2)
                    warnings.simplefilter('default', RuntimeWarning)  # reset filter
    else:
        @classmethod
        def stop_tracking(cls, segment: str) -> None:
            """do nothing, nothing was tracked"""
            return
    
    @classmethod
    def reset(cls):
        """resets all tracked times"""
        cls._TRACKED_SEGMENTS: dict[str, list[int]] = {}
        cls._CURRENTLY_TRACKED: dict[str, bool]     = {}
        
    @classmethod
    def all_times(cls) -> dict[str, list[int]]:
        """returns all tracked times as stored internally

        Returns:
            dict[str, list[int]]: copy of timing
        """
        return deepcopy( cls._TRACKED_SEGMENTS )
    
    @classmethod
    def total_time(cls, segment: str|Callable) -> int:
        """returns total execution time for specified segment

        Args:
            segment (str|Callable): name of tracked segment/function

        Returns:
            int: total time in <ns> (0 if not existent)
        """
        _name = segment if isinstance(segment, str) else segment.__name__
        return sum( cls._TRACKED_SEGMENTS.get(_name, [0]) )
    
    @classmethod
    def get_times(cls, segment: str|Callable) -> list[int]:
        """returns all execution times for specified segment

        Args:
            segment (str|Callable): name of tracked segment/function

        Returns:
            int: total time in <ns> (0 if not existent)
        """
        _name = segment if isinstance(segment, str) else segment.__name__
        return cls._TRACKED_SEGMENTS.get(_name, [0])

    @classmethod
    def create_plot(cls, avg_time: bool = True, save_at: str = None, width: float = None, height: float = None,
                    dpi: float = None, show_errors: bool = True, title_appendix: str = "") -> tuple[Figure, Axes]:
        """creates bar plot of all tracked segments.
        
        Args:
            avg_time (bool, optional): if avg time should be shown, otherwise total time. Defaults to True.
            save_at (str, optional): path to file where it should be saved. Defaults to None.
            width (float, optional): width in inches. Defaults to None.
            height (float, optional): height in inches. Defaults to None.
            dpi (float, optional): dpi. Defaults to None.
            show_errors (bool, optional): if standard deviation should be drawn in. Defaults to True.
            title_appendix (str, optional): After the regular title, what should be added (no whitespace in between!)
        
        Returns:
            tuple[Figure, Axes]: _description_
        """
        fig, ax = plt.subplots()
        if dpi:
            fig.set_dpi(dpi)
        if width:
            fig.set_figwidth(width)
        if height:
            fig.set_figheight(height) 
        
        # prepare data for mean time plotting
        func = np.mean if avg_time else np.sum
        _plot_times = { seg: func(times) for seg, times in cls._TRACKED_SEGMENTS.items() }
        
        segments = []
        times = []  # in ms
        std_dev = []
        called = []
        
        for _seg, _avg in sorted( _plot_times.items(), key=lambda x: x[1] ):
            segments.append(_seg)
            times.append(_avg * 1e-6)
            std_dev.append( np.std( cls._TRACKED_SEGMENTS[_seg] ) )
            called.append( len(cls._TRACKED_SEGMENTS[_seg]) )
        
        y_pos = np.arange( len(segments) )
        
        # plot
        ax.set_axisbelow(True)
        ax.grid(True, axis='x')
        
        error_kw = {
            "ecolor": (0.0, 0.0, 0.0, 0.3),
            "capsize": 6
        }
        bars = ax.barh(y_pos, times, xerr=std_dev if show_errors else None, align='center', error_kw=error_kw)
        ax.bar_label(
            bars, labels=[ f"{round(t, 2)}ms" for t in times ], 
            label_type="center", fontsize=6
        )  # show exact value in ms
        ax.set_yticks(y_pos, labels=segments)
        
        # right side displaying how often it was called
        ax2 = ax.twinx()
        ax2.set_yticks(y_pos, labels=called)
        ax2.set_ylim(*ax.get_ylim())
        
        # ax.invert_yaxis()  # labels read top-to-bottom
        ax.set_xlabel('Time in ms')
        ax.set_ylabel('Segments')
        ax.set_title( ('Average execution time' if avg_time else 'Total execution time') + title_appendix )
        
        ax2.set_ylabel('Executed <n> times')
        
        fig.tight_layout()
        
        if save_at:
            fig.savefig( save_at, dpi=dpi or 'figure' )
        
        return fig, ax
