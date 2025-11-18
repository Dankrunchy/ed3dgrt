from __future__ import annotations
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt 
from matplotlib import animation
from PIL import Image
from tqdm import tqdm
from typing import Union

try:
    from IPython.display import HTML
    HTMLType = HTML
except ImportError:
    HTMLType = str


class Animation:
    """Sets up everything to create an HTML Video Animation based on individual frames,
    instead of a Callable function, only requirement is to have enough buffer for all frames"""
    @classmethod
    def from_files(cls, images: list[str|Path], fps: int = 30) -> Animation:
        """creates a new Animation class (to create a video) from existing png/jpg files"""
        animation = cls(fps)
        for img_path in tqdm(images):
            try:
                im_frame = Image.open( str(img_path) )
                animation.add_frame( np.array( im_frame ) )
            except AttributeError:
                print(f"{str(img_path)} has a different shape than previous frames, skip frame")
                continue
            except:
                print(f"could not load {str(img_path)}")
                continue
        return animation      
    
    @classmethod
    def from_folder(cls, folder: str|Path, fps: int = 30) -> Animation:
        """creates a new Animation class (to create a video) from existing png/jpg files existing in a folder.  
        Frames are loaded alphabetically and all non image files will be ignored"""
        f_path = Path( str(folder) )
        assert f_path.exists(), f"{folder} does not exist or could not be accessed"
        
        # load files 
        # TODO sort by numbers
        files = sorted( list( f_path.iterdir() ), key=lambda p: ( len(str(p)), p ) )
            
        return cls.from_files(files, fps)
        
    def __init__(self, fps: int = 30) -> None:
        # stores all frames here
        self.image_buffer: list[NDArray] = []
        self.fps = fps

        # self.figure = plt.figure( dpi=1 )
        # self.axes   = plt.Axes(self.figure, [0., 0., 1., 1.])
        # self.figure.add_axes(self.axes)
        self.figure, self.axes = plt.subplots( squeeze=True )
        self.figure.set_dpi(1)
        plt.close() # don't show image

        # helper variables:
        self._image: plt.image.AxesImage = None
        self._img_shape: tuple[int,...] = None
        self._width: float = None
        self._height: float = None

    def _animate(self, _frame_number: int):
        self._image.set_array(self.image_buffer[_frame_number])
        return [self._image]

    def add_frame(self, new_frame: NDArray):
        """raises `AttributeError` if `new_frame` has a different dimension than the base frame"""
        if not self._image or self._img_shape == new_frame.shape:
            # valid new frame or initial frame
            new_frame = new_frame.copy()    # to prevent static image if buffer is overwritten
            self.image_buffer.append(new_frame)
            if not self._image:
                # setup new base frame
                h, w = new_frame.shape[:2]
                self._height, self._width = h, w
                self.figure.set_size_inches( w, h )
                self._image = self.axes.imshow(new_frame, interpolation='none', aspect=1, vmin=0, vmax=1)
                self._img_shape = new_frame.shape
        else:
            # invalid
            raise AttributeError(f"New frame has a different shape than previous frames:\n{new_frame.shape}!={self._img_shape}")

    def to_html(self, *, show_axes: bool = True, fps: int = None) -> Union["str", "HTML"]:#
        """creates an inline HTML video for notebooks"""
        fps = fps if fps else self.fps
        if show_axes:
            self.axes.set_axis_on()
        else:
            self.axes.set_axis_off()
            self.figure.tight_layout(pad=0)
        return HTMLType(
            animation.FuncAnimation(self.figure, self._animate, frames=len(self.image_buffer), interval=1000/fps, blit=False).to_html5_video()
        )

    def to_file(self, file_destination: str|Path, *, frame_limit: int = None, show_axes: bool = False, fps: int = None):
        """creates an video at `file_destination`. The filename should end on `'.mp4'` but other video
        formats might also be supported"""
        fps = fps if fps else self.fps
        self.figure.set_dpi(200)
        if show_axes:
            self.axes.set_axis_on()
            self.figure.set_size_inches( (self._width*1.05)/200 , (self._height*1.05)/200 )
            self.figure.tight_layout(pad=1.05)
        else:
            self.axes.set_axis_off()
            self.figure.set_size_inches( self._width/200, self._height/200 )
            self.figure.tight_layout(pad=0)
        
        ani = animation.FuncAnimation(
            self.figure, self._animate, frames=min(frame_limit or len(self.image_buffer), len(self.image_buffer)), 
            interval=1000/fps, blit=False
        )
        ani.save( str( file_destination ) )