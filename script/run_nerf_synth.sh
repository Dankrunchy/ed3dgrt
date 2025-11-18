#!/bin/bash

BASE_DIR=$(dirname $(dirname $(realpath $0)))

ROOT_DIR="${BASE_DIR}/datasets/nerf_synthetic"
LIST="chair drums ficus hotdog lego materials mic ship"

for i in ${LIST}; do
	    python train.py --eval \
        -s ${ROOT_DIR}/${i} \
		-m ${BASE_DIR}/output/NeRF_Syn/${i}/default \
        --iterations=30_000 \
        --max_objects=3_000_000 \
        --position_lr_init=0.00016 \
        --densify_grad_threshold=0.0002 \
        --densify_from_iter=500 \
        --densify_until_iter=15_000
done
