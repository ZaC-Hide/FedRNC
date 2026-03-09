# FedRNC: Addressing Spatio-Temporal Label Misalignment in Federated Noisy Class-Incremental Learning
The implementation of FedRNC.

## Requirements
The needed libraries are in requirements.txt.

## Dataset preparation:
EMNIST-Letters and CIFAR100 can be automatically downloaded with ```torchvision.datasets```

Tiny-ImageNet can be downloaded from: http://cs231n.stanford.edu/tiny-imagenet-200.zip
After downloading, extract it and place the folder as follows：
      "datasets/PreciseFCL/tiny-imagenet-200"                

## Data partitioning file：
To create your own data partitioning file:

      python split_dataset.py 

The generated .pkl file should be placed in:

      "datasets/PreciseFCL"


## Experiments
To run on EMNIST-Letters, excute:

      python main.py --dataset EMNIST-Letters --algorithm avg --target_dir_name output  --num_glob_iters 60 --data_split_file "EML_split_cn4_tn6_cet2_cs2_s2571.pkl" --noise_range 0.3 0.5


To run on tiny-ImageNet, excute:

      python main.py --dataset imagenet --algorithm avg --target_dir_name output  --num_glob_iters 60 --data_split_file "imgnet_split_cn4_tn6_cet2_cs2_s2571.pkl" --noise_range 0.3 0.5

To run on CIFAR100, excute:

      python main.py --dataset CIFAR100 --algorithm avg --target_dir_name output  --num_glob_iters 60 --data_split_file "cifar100_split_cn4_tn6_cet2_cs2_s2571.pkl" --noise_range 0.3 0.5

## Reference
The code structure is based on the code in [AF-FCL](https://github.com/zaocan666/AF-FCL).

