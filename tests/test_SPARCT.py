import numpy as np
from numpy.typing import NDArray

import pandas as pd
import torch
from torch import Tensor

import cupy as cp

import timeit
from pathlib import Path

from typing import Callable


_cuda_defrag = cp.RawModule(
    code=( Path(__file__).parent.parent / "scene" / "cuda_utils" / "defrag.cu" ).read_bytes().decode(),
)
_cuda_defrag.compile()
# usable for all datatypes as long as same amount of bytes i.e. (4, 12, 16)
_defragment_byte_kernel     = _cuda_defrag.get_function("defragment_int8")
_defragment_float_kernel    = _cuda_defrag.get_function("defragment_float")


def torch_mask_retrieval(tensor: Tensor, mask: Tensor) -> Tensor:
    """simple masking, must be on GPU

    Args:
        tensor (Tensor): flat tensor
        mask (Tensor): boolean mask, same shape as tensor

    Returns:
        Tensor: tensor[mask]
    """
    return tensor[mask]


def SPARCT_rebundle(tensor: Tensor, mask: Tensor, to_delete: Tensor, cum_mask: Tensor) -> NDArray:
    """Must be on GPU

    Args:
        array (Tensor): _description_
        mask (Tensor): only allocated, not filled
        to_delete(Tensor): index mask
        cum_mask (Tensor): only allocated

    Returns:
        NDArray: _description_
    """
    tensor_len = tensor.shape[0]
    _to_delete_counter = to_delete.shape[0]
    
    if _to_delete_counter == 0:
        return tensor
    
    s = cp.cuda.Stream()
    with s:
        # prefix_sum = cp.cumsum(mask)
        # _to_delete_counter = prefix_sum[-1]
       
        threads    = min(_to_delete_counter, 1024)    # how many threads per block (1024, is hardware limit)
        grid_size  = ( (_to_delete_counter-1) // threads ) + 1 # as many blocks as to run on entire to_delete block
        
        # create mask from index mask 
        # (could be made faster with custom kernel only writing to mask indixes bigger than new_size 
        # (or use smaller mask and shift))
        mask[to_delete] = 1
        
        # create cumulative mask
        # cum_mask = cp.zeros(_to_delete_counter+1, dtype=cp.uint32)
        # cum_mask = torch.zeros(_to_delete_counter+1, dtype=torch.int32, device="cuda")
        # # leave first element as comparative basis without causing MemoryErrors
        # cp.cumsum( mask[ tensor_len-_to_delete_counter : tensor_len ], dtype=cp.uint32, out=cum_mask[1:] )
        torch.cumsum( mask[ tensor_len-_to_delete_counter : tensor_len ], dim=0, dtype=torch.int32, out=cum_mask[1:_to_delete_counter+1] )
        # cum_mask[0] = 0 # access is really slow

        # Defrag float
        _defragment_float_kernel( (grid_size,), (threads, ), 
            (
                tensor.data_ptr(), np.int32(tensor_len), to_delete.data_ptr(), np.int32(_to_delete_counter), 
                0, cum_mask[1:].data_ptr()
            ) 
        )    # grid, block and arguments, shared memory in bytes
    s.synchronize()


def get_array_mask_pair(size: int, retrieval_percentage: float = 1.0) -> NDArray:
    array = np.empty(size, dtype=np.float32)
    
    mask = (np.random.rand(size) - 1e-12) <= retrieval_percentage
    
    return array, mask


def remove_best_and_worst(times: list[float]) -> NDArray:
    times = sorted(times)
    return np.asarray(times[1:-1])


def prepare_torch(tensor: Tensor, mask: Tensor) -> Callable:
    mask = ~mask # inverted tensor (keep data required)
    return lambda: torch_mask_retrieval(tensor, mask)


def prepare_SPARCT(tensor: Tensor, mask: Tensor) -> Callable:
    to_delete = torch.arange(tensor.shape[0]).cuda()[mask] # assume that to_delete is given in a list format
    mask = torch.zeros_like(tensor, dtype=torch.int8, device="cuda")
    
    cum_mask = torch.zeros(tensor.shape[0]+1, dtype=torch.int32, device="cuda")
    
    return lambda: SPARCT_rebundle(tensor, mask, to_delete, cum_mask)


if __name__ == '__main__':
    number = 100   # how many samples for total time
    
    _dir = Path(__file__).parent / 'tmp'
    _dir.mkdir(exist_ok=True)
    
    test_sizes = 10 ** np.arange(1, 8+1)
    
    test_percentages = np.asarray([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99, 100]) / 100
    
    tmr = lambda: torch_mask_retrieval(tensor, t_mask)
    
    for _name, _function in [("masks", prepare_torch), ("SPARCT", prepare_SPARCT)]:
        means = np.zeros((*test_sizes.shape, *test_percentages.shape), dtype=np.float32)
        stds  = np.zeros((*test_sizes.shape, *test_percentages.shape), dtype=np.float32)
        
        for i, _size in enumerate(test_sizes):
            for j, _perc in enumerate(test_percentages):
                array, mask = get_array_mask_pair(_size, _perc)
                
                tensor = torch.from_numpy(array).cuda()
                t_mask = torch.from_numpy(mask).cuda()
                
                times = remove_best_and_worst(timeit.repeat(
                    _function(tensor, t_mask),
                    repeat=12,
                    number=number
                ))
                # divide by amount of repetitions
                times /= number
                # into us
                times *= 1_000_000
                
                means[i,j] = np.mean(times)
                stds[i,j]  = np.std(times)
                
        
        # data = [ [ f"{item[0]}" for item in row ] for row in zip(means, stds)]
        data = np.empty_like(means, dtype=object)
        
        for i in range(*test_sizes.shape):
            for j in range(*test_percentages.shape):
                data[i,j] = f"${round(float(means[i,j]), ndigits=2)} \\pm {round(float(stds[i,j]), ndigits=2)}$"
        
        df = pd.DataFrame(data, index=test_sizes, columns=test_percentages, dtype=str)
        (_dir / f"{_name}.latex").write_text(df.to_latex())
        
        df = pd.DataFrame(data.T, columns=test_sizes, index=test_percentages, dtype=str)
        (_dir / f"{_name}_inv.latex").write_text(df.to_latex())