import os
import pickle
from typing import Any
import numpy as np
import torchvision.datasets as datasets
from torchvision import transforms
import random
import torch.utils.data as data
import glog as logger
from datasets.PreciseFCL.tiny_imagenet import *
from data.datasets import input_dataset

def testify_client_y_list(y_list, inds, client_y_list):
    y_list = np.array(y_list)
    for c_i in range(len(inds)):
        for t_i in range(len(inds[c_i])):
            y_c_t = y_list[np.array(inds[c_i][t_i])]
            y_c_t_set = set(y_c_t)
            assert y_c_t_set==set(client_y_list[c_i][t_i])

def split_data_from_inds(data, inds):
    data_reshape = {}
    for c_i in range(len(inds)):
        x_c = []
        y_c = []
        for t_i in range(len(inds[c_i])):
            inds_c_t = inds[c_i][t_i]
            x_c_t = [data[i][0] for i in inds_c_t]
            y_c_t = [data[i][1] for i in inds_c_t]

            x_c.append(x_c_t)
            y_c.append(y_c_t)
        
        data_reshape['client_%d'%c_i] = {'x': x_c, 'y': y_c}
    
    return data_reshape

def malicious_dataset(data_train_d, data_test_d, unique_labels, malicious_client_num=1):
    clients_names = list(data_train_d.keys())
    random.shuffle(clients_names)
    assert malicious_client_num <= len(clients_names)
    malicious_clients = clients_names[:malicious_client_num]
    

    y_changes_record = []

    for malicious_c in malicious_clients:
        y_list = []
        for y_task in data_train_d[malicious_c]['y']:
            y_list += y_task
        y_set = set(y_list)
        for yi in y_set:
            y_change = random.choice(list(range(unique_labels)))
            y_changes_record.append(y_change)  
            
            def replace_y(data_d):
                ys_replace = []
                for y_task_ in data_d[malicious_c]['y']:
                    y_task_np = np.array(y_task_)
                    
                    y_task_np[y_task_np == yi] = y_change
                    ys_replace.append(y_task_np.tolist())
                    
                return ys_replace
            
            data_train_d[malicious_c]['y'] = replace_y(data_train_d)
            data_test_d[malicious_c]['y'] = replace_y(data_test_d)

    return data_train_d, data_test_d, y_changes_record
    









def malicious_dataset_with_noisep(args,data_train_d, data_test_d, malicious_client_num=1, gamma_c=None,
                                 primary_target_class=73, chosen_noise_class=32,
                                 enable_random_relabel=False, enable_random_remove=False):
    np.random.seed(121)
    random.seed(121) 
    clients_names = list(data_train_d.keys())
    
    assert malicious_client_num <= len(clients_names)
    malicious_clients = clients_names[:malicious_client_num]

    if gamma_c is None:
        gamma_c = np.random.uniform(low=1.0, high=1.0, size=malicious_client_num)


    all_labels = set()
    for client in clients_names:
        for y_task in data_train_d[client]['y'] + data_test_d[client]['y']:
            all_labels.update(y_task)
    all_labels = list(all_labels)
    print(f"All classes in dataset: {all_labels}")


    for idx, malicious_c in enumerate(malicious_clients):
        gamma = gamma_c[idx]
        print(f"\nProcessing client {malicious_c} with gamma {gamma}")
        

        for task_idx, y_task in enumerate(data_train_d[malicious_c]['y']):
            y_task_np = np.array(y_task)

            

            task_classes = np.unique(y_task)
            
            

            
                
            
            

            
            if enable_random_remove:
                       
                
                class_to_delete = np.random.choice(
                            task_classes, 
                            size=2,          
                            replace=False    
                        )

                target_class = [c for c in task_classes if c not in class_to_delete]

                delete_class_indices = np.where(np.isin(y_task_np, class_to_delete))[0]
                

                
                
                other_class_indices = np.where(~np.isin(y_task_np, class_to_delete))[0]

                num_noise = len(delete_class_indices)
                num_clean = len(other_class_indices)


                a = random.uniform(*args.noise_range)  
                if a <= 1e-8:
                    print(f"[INFO] client={malicious_c}, task={task_idx}: noise rate a=0, skip noise injection.")
                    continue

                max_retain_num = num_noise

               
                max_retain_by_clean = int(num_clean * a / (1 - a))

                
                retain_num = min(max_retain_num, max_retain_by_clean)

                
                retain_num_clean = int((1 - a) / a * retain_num)

               
                retain_num_clean = min(retain_num_clean, num_clean)
                
                
                if retain_num == 0 or retain_num_clean == 0:
                    print(f"[WARN] Skipping task {task_idx} on client {malicious_c} due to insufficient data.")
                    continue
                
                
                retain_delete_class_indices = np.random.choice(
                            delete_class_indices,
                            size=retain_num,
                            replace=False
                        )
                
                
                
                retain_delete_class_indices_clean = np.random.choice(
                            other_class_indices,
                            size=retain_num_clean,
                            replace=False
                        )
                
                
                

                
                
                
                retain_indices = np.concatenate([retain_delete_class_indices_clean, retain_delete_class_indices])
                
                print(len(retain_indices))
                
                data_train_d[malicious_c]['x'][task_idx] = [data_train_d[malicious_c]['x'][task_idx][i] for i in retain_indices]
                print(f"Deleted 80% of class {class_to_delete} samples: {len(delete_class_indices) - retain_num} removed")
                y_task_np = y_task_np[retain_indices]
                
                data_train_d[malicious_c]['y'][task_idx] = y_task_np.tolist()

                noise_indices = np.where(np.isin(y_task_np, class_to_delete))[0]
                
                noise_sample_count = int(len(noise_indices))
                target_class = [c for c in task_classes if c not in class_to_delete]
                print(target_class)
                
                



                if 'list' not in data_train_d[malicious_c]:
                    

                    data_train_d[malicious_c]['list'] = [
                        [False] * len(task_samples)  
                        for task_samples in data_train_d[malicious_c]['x']
                    ]

                

                half_count = len(noise_indices)

                selected_noise_indices = np.random.choice(noise_indices, size=int(half_count), replace=False)
                
                for noise_idx in selected_noise_indices:

                    
                    data_train_d[malicious_c]['list'][task_idx][noise_idx] = y_task_np[noise_idx]  
                    y_task_np[noise_idx] = np.random.choice(target_class) # �ؼ��޸ĵ�
            

                    
                    
                        


                data_train_d[malicious_c]['y'][task_idx] = y_task_np.tolist()






            if enable_random_relabel and len(task_classes) > 1:

                src_classes = np.random.choice(
                            task_classes, 
                            size=2,          
                            replace=False   
                        )
                
             
                possible_target_classes = [c for c in task_classes if c not in src_classes]
                
               
                noise_indices = np.where(np.isin(y_task_np, src_classes))[0]
                noise_sample_count = len(noise_indices)

               
                if noise_sample_count > 0:
                    for noise_idx in noise_indices:
                        
                        target_class = np.random.choice(possible_target_classes)
                        y_task_np[noise_idx] = target_class
                    
                    print(f"Relabeled {noise_sample_count} samples from classes {src_classes} to random classes in {possible_target_classes}")

                
                data_train_d[malicious_c]['y'][task_idx] = y_task_np.tolist()

            # print(data_train_d[malicious_c]['list'])
                
            
            
          
            

    return data_train_d, data_test_d, all_labels, chosen_noise_class, gamma_c




def get_dataset(args, dataset_name, datadir, data_split_file):
    train_transform = transforms.Compose([transforms.RandomCrop((32, 32), padding=4),
                                    transforms.RandomHorizontalFlip(p=0.5),
                                    transforms.ColorJitter(brightness=0.24705882352941178),
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
    test_transform = transforms.Compose([transforms.Resize(32), transforms.ToTensor(), 
                                        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
    if dataset_name=='EMNIST-Letters' :
        unique_labels = 26
    

        data_train = datasets.EMNIST(datadir, 'letters', download=True, train=True, transform=transforms.ToTensor(), target_transform=lambda x:x-1)
        data_test = datasets.EMNIST(datadir, 'letters', download=False, train=False, transform=transforms.ToTensor(), target_transform=lambda x:x-1)

    elif dataset_name=='CIFAR100':
        unique_labels = 24

        data_train = datasets.CIFAR100(datadir, download=False, train=True)
        data_test = datasets.CIFAR100(datadir, download=False, train=False)

    elif args.dataset=='CIFAR100N':
        unique_labels = 96
        args.noise_path = './data/CIFAR-100_human.pt'
        data_train,data_test,num_classes,num_training_samples = input_dataset(args.dataset,args.noise_type, args.noise_path, args.is_human)

    elif args.dataset == 'imagenet':
        unique_labels = 200
        data = Tiny_Imagenet('./datasets/PreciseFCL/tiny-imagenet-200')
        data.get_data()
        
        data_train = [[img, label] for img, label in zip(data.train_data, data.train_targets)]
        data_test = [[img, label] for img, label in zip(data.test_data, data.test_targets)]




    

    train_y_list = [data_train[i][1] for i in range(len(data_train))]
    test_y_list = [data_test[i][1] for i in range(len(data_test))]

    with open(os.path.join(datadir, data_split_file), 'rb') as f:
        split_data = pickle.load(f)


    
    data_train_reshape = split_data_from_inds(data_train, split_data['train_inds'])
    data_test_reshape = split_data_from_inds(data_test, split_data['test_inds'])


    data_train_reshape, data_test_reshape, all_labels, chosen_noise_class, gamma_c = malicious_dataset_with_noisep(args,data_train_reshape, data_test_reshape,
                                                                    malicious_client_num=args.malicious_client_num,enable_random_remove=True)

    return {'client_names': list(data_train_reshape.keys()), 'train_data': data_train_reshape, 'test_data': data_test_reshape, 'unique_labels': unique_labels, 'all_labels' : all_labels, 'chosen_noise_class' : chosen_noise_class, 'gamma_c' : gamma_c}


class Transform_dataset(data.Dataset):
    def __init__(self, X, Y, transform=None) -> None:
        super().__init__()
        self.X = X
        self.Y = Y
        self.transform = transform
    
    def __getitem__(self, index: Any) -> Any:
        x = self.X[index]
        y = self.Y[index]
        if self.transform:
            x = self.transform(x)
        return x,y

    def __len__(self) -> int:
        return len(self.X)