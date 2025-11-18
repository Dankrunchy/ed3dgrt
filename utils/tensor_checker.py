from typing import Type
from torch import Tensor
from numpy import ndarray as nparray
from cupy import ndarray as cparray
import warnings


class TensorChecker:
    """
    can be used by classes either by extending `CustomClass(TensorChecker)` or by defining a new object
    `tc = TensorChecker(*tensors)` and manually adding the tensors (and their respective names).
    It is advised however to use this class by extension since it can then be automatically checked whenever 
    a value is changed.  
    Don't forget to call `super().__init__()`!
    
    This class' sole purpose is to detect when the memory address of a tensor changes, 
    leading to dangling pointers and errors. A warning will be given whenever the address changes
    """
    CHECKED_CLASSES = set()
    __DEBUG = False # required for __setattr__ to work during init
    
    @classmethod    
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.CHECKED_CLASSES.add(cls)
    
    @classmethod
    def get_checked_classes(cls) -> set[Type]:
        return cls.CHECKED_CLASSES

    def __init__(self, *types_to_track: Type, DEBUG=True, VERBOSE=False):
        """tracks torch.Tensor by default, additional trackable types may be added"""
        self.__TYPES = tuple( [ Tensor, nparray, cparray, *types_to_track ] )
        self.__VERBOSE = VERBOSE
        # tracks ids of tensors
        self.__TRACKED_TENSORS: dict[str, (Type, int)] = dict()
        self.__DEBUG = DEBUG

    def __setattr__(self, name, value):
        """
        if a new variable is created or altered it will be checked if it is/was a tensor and will be monitored
        from here on out.
        """
        if self.__DEBUG:
            # if name not in ["_TensorChecker__DEBUG", "_TensorChecker__TRACKED_TENSORS", "_TensorChecker__TYPES", "_TensorChecker__VERBOSE"]:
            existing_type, existing_id = self.__TRACKED_TENSORS.get(name, (None, None))
            new_type = type(value)
            if isinstance( value, self.__TYPES ):
                # subclass properties
                # try:
                #     # assume torch like array is tracked
                #     _id_value = value.data_ptr()
                # except AttributeError:
                #     # track reference itself
                #     _id_value = id( value )
                
                if isinstance( value, Tensor ):
                    _id_value = value.data_ptr()
                elif isinstance( value, nparray ):
                    _id_value = value.ctypes.data
                elif isinstance( value, cparray ):
                    _id_value = value.data.ptr
                else:
                    _id_value = id( value )

                # start tracking or check if id changes
                if existing_id is not None:
                    if existing_type != new_type:
                        warnings.warn(
                            f"Object '{self.__class__.__name__}.{name}' just changed type from {existing_type} to {new_type}",
                            category=RuntimeWarning,
                            stacklevel=2
                        )
                        # set new id
                        self.__TRACKED_TENSORS[ name ] = (new_type, _id_value)

                    # check if id changes
                    elif existing_id != _id_value:
                        warnings.warn(
                            f"Object '{self.__class__.__name__}.{name}' just changed memory location",
                            category=RuntimeWarning,
                            stacklevel=2
                        )
                        # set new id
                        self.__TRACKED_TENSORS[ name ] = (new_type, _id_value)
                else:
                    self.__TRACKED_TENSORS[ name ] = (new_type, _id_value)
                        
                    if self.__VERBOSE:
                        print(f"start tracking new object '{self.__class__.__name__}.{name}'")
            elif existing_type and existing_type != new_type:
                warnings.warn(
                    f"Object '{self.__class__.__name__}.{name}' just changed type from {existing_type} to {new_type}. Tracking is stopped for this type",
                    category=RuntimeWarning,
                    stacklevel=2
                )
                # remove tracking
                del self.__TRACKED_TENSORS[name]
            
        super().__setattr__(name, value)
        

    def __delattr__(self, name):
        """
        whenever a variable is deleted from this class `del self.x` the variable is removed from the tracked variables (if existent). This is necessary so that ressources can be freed
        """
        if self.__DEBUG:
            stored = self.__TRACKED_TENSORS.pop(name, None)
            if stored:
                print(f"Object '{self.__class__.__name__}.{name}' was just deleted")

        super().__delattr__(name)