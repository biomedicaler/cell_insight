#!/bin/bash
python train_models.py --data_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1 --output_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/inference_results --checkpoint_save_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/checkpoints\
&& 
python train_models.py --data_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_2 --output_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_2/inference_results --checkpoint_save_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_2/checkpoints\
&& 
python train_models.py --data_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_3 --output_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_3/inference_results --checkpoint_save_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_3/checkpoints\
&& 
python train_models.py --data_dir /mnt/disk1/cell_space/dataset/livecell --output_dir /mnt/disk1/cell_space/dataset/livecell/inference_results --checkpoint_save_dir /mnt/disk1/cell_space/dataset/livecell/checkpoints\
&& 
python train_models.py --data_dir /mnt/disk1/cell_space/dataset/tissue_img_9_17 --output_dir /mnt/disk1/cell_space/dataset/tissue_img_9_17/inference_results --checkpoint_save_dir /mnt/disk1/cell_space/dataset/tissue_img_9_17/checkpoints\



