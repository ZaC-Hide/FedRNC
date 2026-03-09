import glog as logger
import torch
import time
import numpy as np
import random
import os
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math
import torch.optim as optim
import copy

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor


from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from matplotlib import colormaps
from sklearn.decomposition import PCA
from FL.users.FCLuser import FCLUser
from FL.servers.serverbase import Server
from FL.FLNet.model import FCLModel
from utils.dataset import get_dataset
from utils.model_utils import read_user_data
from utils.utils import str_in_list
from collections import Counter
from collections import defaultdict
from torch.utils.data import DataLoader
from datetime import datetime
from typing import List, Tuple,Dict
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity

class FCLServer(Server):
    def __init__(self, args, model:FCLModel, seed):
        super().__init__(args, model, seed)

        self.classifier_global_mode = args.classifier_global_mode
        self.use_adam = 'adam' in self.algorithm.lower()
        self.data = get_dataset(args, args.dataset, args.datadir, args.data_split_file)
        self.unique_labels = self.data['unique_labels']
        self.classifier_head_list = ['classifier.fc_classifier', 'classifier.fc2']
        self.init_users(self.data, args, model)
        
        all_labels = self.data['all_labels']
        chosen_noise_class = self.data['chosen_noise_class']
        gamma_c = self.data['gamma_c']

        logger.info(f"All labels in dataset: {all_labels}")
        logger.info(f"Chosen noise class: {chosen_noise_class}")
        logger.info(f"Client noise levels: {gamma_c}")
        
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        logger.info('Using device: ' + str(device))
        self.device = device

        for u in self.users:
            u.model = u.model.to(device)

        # server model:
        self.model.to(device)
        # self.gaussian_intiailize(self.model.classifier)

    def init_users(self, data, args, model):
        self.users = []
        self.total_data = []
        self.totallabel = []
        total_users = len(data['client_names'])
        for i in range(total_users):
            id, train_data, test_data, label_info = read_user_data(i, data, dataset=args.dataset, count_labels=True, task = 0)
            train_data = [(X, y, z,li,1) for (X, y,z,li) in train_data]
            # count total samples (accumulative)
            self.total_train_samples +=len(train_data)
            self.total_test_samples += len(test_data)
            id = i
            # sample_size = round(len(train_data) * 0.3)
            

            
            # sampled_data = random.sample(train_data, sample_size)
            self.total_data=[] 
            print('globmemnum',len(train_data))
            train_data = train_data
            # ============ initialize Users with data =============
            
            user=FCLUser(
                args,
                id, 
                model, 
                train_data, 
                self.total_data,
                train_data,
                test_data, 
                label_info,
                use_adam=self.use_adam,
                my_model_name='fed',
                unique_labels=self.unique_labels,
                classifier_head_list=self.classifier_head_list,
            )
            
            self.users.append(user)
            
            # update classes so far & current labels
            user.classes_so_far.extend(label_info['labels'])
            user.current_labels.extend(label_info['labels'])
            user.timelabels.append(label_info['labels'])
            self.totallabel.extend(label_info['labels'])
        #y_changes_record = self.data.get('y_changes_record', [])
        
        #logger.info(f"y_changes_record contains {len(y_changes_record)} entries: {y_changes_record}")
        
        print('totallabel',self.totallabel)
        logger.info("Number of Train/Test samples: %d/%d"%(self.total_train_samples, self.total_test_samples))
        logger.info("Data from {} users in total.".format(total_users))
        logger.info("Finished creating FedAvg server.")
        
        


    def train(self, args):
        
        N_TASKS = len(self.data['train_data'][self.data['client_names'][0]]['x'])
        
        for task in range(N_TASKS):
            
            cache_data = []
            # ===================
            # The First Task
            # ===================
            if task == 0:

                # update labels info. for the first task
                available_labels = set()
                available_labels_current = set()
                available_labels_past = set()
                for u in self.users:
                    available_labels = available_labels.union(set(u.classes_so_far))
                    available_labels_current = available_labels_current.union(set(u.current_labels))
                    
                for u in self.users:
                    u.available_labels = list(available_labels)
                    u.available_labels_current = list(available_labels_current)
                    u.available_labels_past = list(available_labels_past)
                    #u._init_cache_from_dataset()
            # ===================
            # Initialize new Task
            # ===================
            else:
                self.current_task = task
                
                torch.cuda.empty_cache()
                
                for i in range(len(self.users)):

                    id, train_data, test_data, label_info = read_user_data(i, self.data, dataset=args.dataset, count_labels=True, task = task)
                    train_data = [(X, y, z,li,1) for (X, y,z,li) in train_data]
                     
                    

                    print('client_cache',len(self.total_data[i]))
                    self.users[i].next_task(train_data,self.total_data[i], test_data, label_info)
                    self.totallabel.extend(label_info['labels'])
                print('totallabel',self.totallabel)    
                self.total_data = []   
                # self.total_data = self.total_data + cache_data

                # update labels info.
                available_labels = set()
                available_labels_current = set()
                available_labels_past = self.users[0].available_labels
                for u in self.users:
                    available_labels = available_labels.union(set(u.classes_so_far))
                    available_labels_current = available_labels_current.union(set(u.current_labels))

                for u in self.users:
                    u.available_labels = list(available_labels)
                    u.available_labels_current = list(available_labels_current)
                    u.available_labels_past = list(available_labels_past)
            
            # ===================
            #    print info.
            # ===================
            if True:
                for u in self.users:
                    # u.PIM1 = copy.deepcopy(u.PIM)
                    # u.model = copy.deepcopy(u.PIM)
                    logger.info("classes so far: " + str(u.classes_so_far))
                logger.info("available labels for the Client: " + str(self.users[-1].available_labels))
                logger.info("available labels (current) for the Client: " + str(self.users[-1].available_labels_current))
            

            # 1. server side:
            # 2. user side:
            # ============ train ==============
            globproto  = defaultdict(list)
            globproto1  = defaultdict(list)
            epoch_per_task = int(self.num_glob_iters / N_TASKS)
            for glob_iter_task in range( epoch_per_task):
                
                
                glob_iter = glob_iter_task + (epoch_per_task) * task

                logger.info("\n\n------------- Round number: %d | Current task: %d -------------\n\n"%(glob_iter, task))

                # select users
                # self.selected_users, self.user_idxs=self.select_users(glob_iter, self.num_users, return_idx=True)
                self.selected_users, self.user_idxs = self.select_users(glob_iter, len(self.users), return_idx=True)

                # broadcast averaged prediction model to clients
                # if self.algorithm != 'local':                    
                #     # send parameteres: server -> client
                #     self.send_parameters(mode='all', beta=1)

                chosen_verbose_user = np.random.randint(0, len(self.users))
                self.timestamp = time.time() # log user-training start time

                # ---------------
                #   train user
                # ---------------

                self.pickle_record['train'][glob_iter] = {}

                global_classifier = self.model.classifier
                global_classifier.eval()
                
                for user_id, user in zip(self.user_idxs, self.selected_users): # allow selected users to train
                    # verbose = user_id == chosen_verbose_user
                    verbose = True
                    print('current_traindata_len',len(user.train_data))
                    # perform regularization using generated samples after the first communication round
                    user_result = user.pretrain(
                        glob_iter,
                        glob_iter_task,
                        global_classifier,
                        task,
                        verbose=verbose)
                    
                    
                        
                    # self.pickle_record['train'][glob_iter][user_id] = user_result
                    # print(user_result)
                    # if ((glob_iter)%epoch_per_task==2):
                    # print(user_result)
                    # print(user.train_data)
                    excluded_samples = [item for idx, item in enumerate(user.newdata) if idx in user_result]

                                        
                    # counts = Counter(user_result)
                    # duplicates = {k: v for k, v in counts.items() if v > 1}

                    # print(f"unique_count: {len(counts)}")
                    # print(f"duplicates_count: {len(duplicates)}")

                    # if duplicates:
                    #     print("\nduplicates_detail:")
                    #     for item, cnt in duplicates.items():
                    #         print(f"· '{item}' repete {cnt} times")
                    # else:
                    #     print("None_duplicates")
                    #
                    sig_1_count1 = sum(1 for item in user.train_data if item[4] == 1)
                    sig_0_count1 = sum(1 for item in user.train_data if item[4] == 0)
                    
                    
                    print(f"num_of_current_task_sample : {sig_1_count1}")
                    print(f"num_of_previous_task_sample: {sig_0_count1}")

                    licount1 = sum(1 for item in user.train_data if item[2] is not False)
                    licount0 = sum(1 for item in user.train_data if item[2] is False)
                    
                    
                    print(f"num_of_noise=1 : {licount1}")
                    print(f"num_of_clean=0 : {licount0}")

                    
                    sig_1_count = sum(1 for item in excluded_samples if item[4] == 1)
                    sig_0_count = sum(1 for item in excluded_samples if item[4] == 0)
                    
                   
                    print(f"in excluded_samples,num_of_current_task_sample: {sig_1_count}")
                    print(f"in excluded_samples,num_of_previous_task_sample: {sig_0_count}")

                    li_1_count = sum(1 for item in excluded_samples if item[2] is not False)
                    li_0_count = sum(1 for item in excluded_samples if item[2] is False)
                    
                    
                    print(f"in excluded_samples,num_of_noise: {li_1_count}")
                    print(f"in excluded_samples,num_of_clean: {li_0_count}")

                    # sig0li_1_count = sum(1 for item in excluded_samples if item[2] is not False and item[4] == 0)
                    
                    
                
                    # print(f"how many noise in memory are excluded: {sig0li_1_count}")

                    # sig1li_1_count = sum(1 for item in excluded_samples if item[2] is not False and item[4] == 1)
                    
                    
                
                    # print(f"how many noise in current task are excluded: {sig1li_1_count}")


                    
                    stats = defaultdict(lambda: {'total': 0, 'true_count': 0})
                    error_log = []
                    
                    for idx, item in enumerate(excluded_samples):
                        try:
                            
                            key = item[1].item()
                            
                           
                            value = item[2]
                            is_true = bool(value.item()) if hasattr(value, 'item') else bool(value)
                            
                            
                            stats[key]['total'] += 1
                            if is_true:
                                stats[key]['true_count'] += 1
                                
                        except Exception as e:
                            error_log.append(f"[idx {idx}] exeption type: {type(e).__name__} ({str(e)})")
                            continue

                    

                    for err in error_log[:10]:
                        print(f"{err}")

                    
                    print("\n[statistical report]")
                    sorted_stats = sorted(stats.items(), key=lambda x: x[1]['total'], reverse=True)

                    for key, data in sorted_stats:
                        ratio = data['true_count'] / data['total'] if data['total'] > 0 else 0
                        print(
                            f"▌  item[1] = {key} → "
                            f"total_sample_num: {data['total']} | "
                            f"True_num: {ratio:.1%} ({data['true_count']}/{data['total']})"
                        )
                    

                    
                    
                    # if ((glob_iter_task)%epoch_per_task==9):
                    # if (glob_iter_task==1) and user_id==1:
                    if (glob_iter_task==epoch_per_task-1) :
                        user.newdata = [item for idx, item in enumerate(user.newdata) if idx not in user_result]
                        exdata = [item for idx, item in enumerate(user.newdata) if idx  in user_result]
                    # if ((glob_iter_task)%epoch_per_task==9):
                    #     user.noisedata = [item for idx, item in enumerate(user.newdata) if idx in user_result]
                    newcount1 = sum(1 for item in user.train_data if item[2] is not False and item[4] == 1)
                    print(f"noise remain in current task: {newcount1}")

                    oldcount1 = sum(1 for item in user.train_data if item[2] is not False and item[4] == 0)
                    print(f"noise remain in memory: {oldcount1}")

                    # if ((glob_iter_task)%epoch_per_task==9):
                    if (glob_iter_task==epoch_per_task-1):
                        cache_data = []
                        

                        sampled_data = user.newdata
                        cache_data+=sampled_data
                        print('Current task buffer',len(cache_data))
                        



                        
                        self.total_data.append(cache_data)
                        print('global memory update！',len(self.total_data))
                        # user.train_data =  user.newdata
                        user.train_data =  user.newdata+ user.cache
                        
                        user.newdata = [item for idx, item in enumerate(user.newdata) if idx not in user_result]
                        
                        random.shuffle(user.train_data)
                        user.train_data = self.rebuild_indexes(user.train_data)
                        user.trainloader = DataLoader(user.train_data, user.batch_size, drop_last=True,  shuffle = True)
                        user.iter_trainloader = iter(user.trainloader)
                        if task:
                            user.excludedata += exdata
                        else:
                            user.excludedata = exdata
                        user.exloader = DataLoader(user.excludedata, user.batch_size, drop_last=True,  shuffle = True)
                        user.iter_exloader = iter(user.exloader)
                        user.excludedata = self.rebuild_indexes(user.excludedata)  

            

                
                
            
            if args.dataset == 'CIFAR100':
                classnum=100

            elif args.dataset == 'EMNIST-Letters':
                classnum=26


            elif args.dataset == 'imagenet':
                classnum=200
            prototypes = torch.zeros(classnum,512)
            prototypes1 = torch.zeros(classnum,512)
            for user_id, user in zip(self.user_idxs, self.selected_users): 
                user.model.classifier_optimizer.param_groups[0]['lr']=0.01

            if task:
                flag = 1
            else:
                flag = 0
            for glob_iter_task in range( 2+80*flag):
                
                glob_iter = glob_iter_task + (epoch_per_task) * task

                logger.info("\n\n------------- Round number: %d | Current task: %d -------------\n\n"%(glob_iter, task))

                # select users
                # self.selected_users, self.user_idxs=self.select_users(glob_iter, self.num_users, return_idx=True)
                self.selected_users, self.user_idxs = self.select_users(glob_iter, len(self.users), return_idx=True)

                # broadcast averaged prediction model to clients
                if self.algorithm != 'local':                    
                    # send parameteres: server -> client
                    self.send_parameters(mode='all', beta=1)

                chosen_verbose_user = np.random.randint(0, len(self.users))
                self.timestamp = time.time() # log user-training start time

                # ---------------
                #   train user
                # ---------------

                self.pickle_record['train'][glob_iter] = {}

                global_classifier = self.model.classifier
                global_classifier.eval()
                
       
                
                
                totalnoiselike = []



                for user_id, user in zip(self.user_idxs, self.selected_users): # allow selected users to train
                    # verbose = user_id == chosen_verbose_user
                    verbose = True
                    
                    print('final_traindata_num',len(user.train_data))
                    user_result = user.train(
                        glob_iter,
                        glob_iter_task,
                        global_classifier,
                        task,
                        prototypes,
                        verbose=verbose)
                    licount1 = sum(1 for item in user.train_data if item[2] is not False)
                    licount0 = sum(1 for item in user.train_data if item[2] is False)
                    # if glob_iter_task==70:
                    #     user.model.classifier_optimizer.param_groups[0]['lr']=0.005
                    
                    print(f"in final_traindata，noise_num: {licount1}")
                    print(f"in final_traindata，clean_num: {licount0}")
                    # scheduler.step()  
    
                    
                    current_lr = user.model.classifier_optimizer.param_groups[0]['lr']
                    print(f'Epoch [{glob_iter_task+1}], LR: {current_lr:.6f}')
                curr_timestamp = time.time()
                train_time = (curr_timestamp - self.timestamp) / len(self.selected_users)
                self.metrics['user_train_time'].append(train_time)

                self.timestamp = time.time() # log server-agg start time
                
               

                 
                #=================
                # 2. Server update
                #=================
          
                if self.algorithm != 'local':
                    self.aggregate_parameters_(class_partial=False)
                    
                curr_timestamp=time.time()  # log  server-agg end time
                agg_time = curr_timestamp - self.timestamp
                self.metrics['server_agg_time'].append(agg_time)

                # if glob_iter_task%10 == 0:
                self.send_parameters(mode='all', beta=1)
                if glob_iter_task%10 == 0:
                   self.evaluate_all_(self.totallabel,glob_iter=glob_iter,matrix=True, personal=False)



                # if task>3 and glob_iter_task%5 == 0 and glob_iter_task<21 :
                if task>args.when_stage2added and glob_iter_task == args.warmup_end  :
                # if  glob_iter_task == 10  :
                
                    user_proto = {} 
                    for user_id, user in zip(self.user_idxs, self.selected_users): #  
                        user_proto[user_id] = user.extract(
                                    glob_iter,
                                    glob_iter_task,
                                    global_classifier,
                                    task,
                                    verbose=verbose)
                        for k, v in user_proto[user_id].items():
                            if isinstance(v, (list, tuple, set)):
                                globproto[k].extend(v)
                            else:
                                globproto[k].append(v)
                

                    user_proto_nbuffer = {} 
                    for user_id, user in zip(self.user_idxs, self.selected_users): #  
                        user_proto_nbuffer[user_id] = user.extract1(
                                    glob_iter,
                                    glob_iter_task,
                                    global_classifier,
                                    task,
                                    verbose=verbose)
                        for k, v in user_proto_nbuffer[user_id].items():
                            if isinstance(v, (list, tuple, set)):
                                globproto1[k].extend(v)
                            else:
                                globproto1[k].append(v)
                
                    
                   
                    

                    
                            
                    for cls in range(classnum):
                        if len(globproto[cls]) > 0:
                            # prototypes[cls] = torch.stack([feat for feat, _ ,_ in globproto[cls]]).mean(dim=0)
                            prototypes[cls] = torch.stack([feat for feat, _, _ in globproto[cls]]).mean(dim=0).squeeze()
                        if len(globproto1[cls]) > 0:
                            prototypes1[cls] = torch.stack([feat for feat, _, _ in globproto1[cls]]).mean(dim=0).squeeze()
                           
                               
                
                                   
                if task>args.when_stage2added and glob_iter_task == args.warmup_end:
                    
                    
                    all_class_group_results = {}

                    for user_id, user in zip(self.user_idxs, self.selected_users):
                        print(f'\n=== client {user_id} noise analysis ===')
                        user_class_group_results, _ = self.analyze_user_class_groups_anylen(
                                user_id=user_id,
                                user=user,
                                user_proto=user_proto,
                                user_proto_nbuffer=user_proto_nbuffer,
                                prototypes=prototypes,   
                                classnum=classnum,
                                topk_match=3
                            )

                        
                        all_class_group_results[user_id] = user_class_group_results


                            
                            
                            # user_match_records[user_id]["class_group_matches"].append(class_group_match)

                    



                
                if task > args.when_stage2added and glob_iter_task == 5:
                    for user_id, user in zip(self.user_idxs, self.selected_users):
                        print(f'client{user_id}')

                        totalnoiselike = set()  

                        if user_id not in all_class_group_results:
                            print(f"client {user_id} no matching result,skip")
                            continue

                        user_class_group_results = all_class_group_results[user_id]

                        for group_res in user_class_group_results:
                            
                            cls_group = group_res.get("class_group", None)
                            if not cls_group:
                                
                                cls_group = group_res.get("class_pair", None)
                            if not cls_group:
                                print("no class_group/class_pair ,skip")
                                continue

                            
                            target_classes = list(map(int, list(cls_group)))

                            if not group_res.get("total_matched"):
                                print(f"class group {target_classes} no matching class，skip")
                                continue

                            print(f"\nclass group {target_classes}'s matching result")

                            for classC in group_res["total_matched"]:
                                print(f"=== analysis of matching class {classC}  ===")

                               
                                if classC >= len(prototypes):
                                    
                                    continue
                                protoC = prototypes[classC]
                                if protoC is None or (torch.is_tensor(protoC) and not torch.any(protoC)):
                                    
                                    continue

                                # percentile = f(product)
                                if classC not in group_res.get("products", {}):
                                    
                                    percentile_value = 25
                                else:
                                    product_value = float(group_res["products"][classC])
                                    percentile_value = min(max(product_value * 100, 0), 100)
                                    print(f" Use the percentage {percentile_value:.2f} corresponding to the product value{product_value:.4f}.")

                               
                                noiselike = self._collect_noiselike_for_group(
                                    user_proto=user_proto[user_id],
                                    target_classes=target_classes,     
                                    target_proto=protoC,
                                    percentile_value=percentile_value
                                )
                                print(f"got {len(noiselike)} noise sample")

                                self._relabel_dataset_inplace(
                                    dataset=user.train_data,
                                    idxs=noiselike,
                                    new_label=classC
                                )

                               
                                noiselike2 = self._collect_noiselike_for_group(
                                    user_proto=user_proto_nbuffer[user_id],
                                    target_classes=target_classes,     
                                    target_proto=protoC,
                                    percentile_value=percentile_value
                                )
                                print(f"got {len(noiselike2)} noise sample")

                                self._relabel_dataset_inplace(
                                    dataset=user.excludedata,
                                    idxs=noiselike2,
                                    new_label=classC
                                )

                                totalnoiselike.update(noiselike2)  

                        
                        usertrain_data = [item for item in user.excludedata if item[3] in totalnoiselike]
                        user.train_data += usertrain_data
                        user.train_data = self.rebuild_indexes(user.train_data)
                        user.trainloader = DataLoader(user.train_data, user.batch_size, drop_last=True, shuffle=True)
                        user.iter_trainloader = iter(user.trainloader)

                        

                        

                                
                                
                                                                
                    
                    


                totalnoiselike = []
                
                # for i in range(5):
                #     user_result = user.train1(
                #             glob_iter,
                #             glob_iter_task,
                #             global_classifier,
                #             task,
                #             prototypes=prototypes,
                #             verbose=verbose)
                if self.algorithm != 'local':
                    self.aggregate_parameters_(class_partial=False)
                    
                curr_timestamp=time.time()  # log  server-agg end time
                agg_time = curr_timestamp - self.timestamp
                self.metrics['server_agg_time'].append(agg_time)
                if self.algorithm != 'local':
            # send parameteres: server -> client
                     self.send_parameters(mode='all', beta=1)  

            if self.algorithm != 'local':
            # send parameteres: server -> client
                     self.send_parameters(mode='all', beta=1)            
                
           
            self.evaluate_all_(self.totallabel,glob_iter=glob_iter, matrix=True, personal=False,)

            self.save_pickle()

        # self.save_results(args)
        # self.save_model()

  

    def load_partial_vectors(self,filename):
        
        prototypes = {}
        with open(filename, 'r', encoding='utf-8') as f:
            next(f)  
            for line in f:
                
                cls, dim_str, vec_str = line.strip().split('\t')
                
                
                clean_str = vec_str.strip('[]').replace('...', '')  
                partial_vec = [float(x) for x in clean_str.split(', ')]
                
                prototypes[cls] = partial_vec  
    
        print(f"load{len(prototypes)}prototype")
        return prototypes
    
    def collect_top_distances1(
        self,
        
        features,
        target,
        idx_list
        ,
        percentile
       
    ):
        
       
        distances = torch.norm(features - target, p=1, dim=1)
        
       
        
        
        
        
     
        
        k = 1 + round(0.01 * percentile * (distances.numel() - 1))
        threshold = distances.kthvalue(k).values


      

        return idx_list[distances <= threshold].tolist()
    
    def collect_top_distancesforsuggest(
        self,
        
        target_cls,
        data: Dict[any, List[Tuple[torch.Tensor, int,int]]],  
        target: torch.Tensor,
        percentile: float
    ) -> List[int]:
        
        assert isinstance(data, dict), f"Expected dict, got {type(data)}"
        assert all(isinstance(sublist, List) for sublist in data.values()), "error1"
        assert all(isinstance(item, Tuple) for sublist in data.values() for item in sublist), "error_strut"
        new_data = defaultdict(list)

        total_samples = sum(len(sublist) for sublist in data.values())  
        
        target = torch.tensor(target)
        features = torch.empty((total_samples, *target.shape), dtype=torch.float32)
        # features = torch.empty((total_samples, len(target)), dtype=torch.float32)
        idx_list = torch.empty(total_samples, dtype=torch.long)
        cls_list = torch.empty(total_samples, dtype=torch.long)
        # target_set = set(noise)
        
        ptr = 0
        

        

        
        for key, sublist in data.items():
            
            filtered_sublist = [
                (feat, idx, cls)
                for feat, idx, cls in sublist
                if cls in target_cls
            ]
            
            new_data[key].extend(filtered_sublist)

        for sublist in new_data.values():  
            if len(sublist) == 0:  
              continue
            sub_len = len(sublist)
            features[ptr:ptr+sub_len] = torch.stack([feat for feat, _ ,_ in sublist])
            idx_list[ptr:ptr+sub_len] = torch.tensor([idx for _, idx,_ in sublist])
            cls_list[ptr:ptr+sub_len] = torch.tensor([cls for _,_,cls in sublist])
            ptr += sub_len
        
        distances = torch.norm(features - target, p=1, dim=1)
        
        
        
     
        
        k = 1 + round(0.01 * percentile * (distances.numel() - 1))
        threshold = distances.kthvalue(k).values
        print('threshold',threshold)
        

        return idx_list[distances <= threshold].tolist()
        
    def collect_top_distances(
        self,
        
        data: Dict[any, List[Tuple[torch.Tensor, int,int]]],  
        target: torch.Tensor,
        percentile: float = 0.3
    ) -> List[int]:
        
        assert isinstance(data, dict), f"Expected dict, got {type(data)}"
        assert all(isinstance(sublist, List) for sublist in data.values()), "Secondarystructure type error"
        assert all(isinstance(item, Tuple) for sublist in data.values() for item in sublist), "Abnormal element structure"
        
        #end
        total_samples = sum(len(sublist) for sublist in data.values()) 
        
        target = torch.tensor(target)
        features = torch.empty((total_samples, *target.shape), dtype=torch.float32)
        # features = torch.empty((total_samples, len(target)), dtype=torch.float32)
        idx_list = torch.empty(total_samples, dtype=torch.long)
        cls_list = torch.empty(total_samples, dtype=torch.long)
        # target_set = set(noise)
        
        ptr = 0

        for sublist in data.values():  
            if len(sublist) == 0:  
              continue
            sub_len = len(sublist)
            features[ptr:ptr+sub_len] = torch.stack([feat for feat, _ ,_ in sublist])
            idx_list[ptr:ptr+sub_len] = torch.tensor([idx for _, idx,_ in sublist])
            cls_list[ptr:ptr+sub_len] = torch.tensor([cls for _,_,cls in sublist])
            ptr += sub_len

        distances = torch.norm(features - target, p=1, dim=1)
        
        idx_arr = np.array(idx_list)
        target_arr = np.array(list(noise))
        noisemask = np.isin(idx_arr, target_arr)
       
        
        k = 1 + round(0.01 * percentile * (distances.numel() - 1))
        threshold = distances.kthvalue(k).values
        print('阈值',threshold)
       

        return idx_list[distances <= threshold].tolist()
    def collect_top_distancesglob(
        self,
        
        
        data: Dict[any, List[Tuple[torch.Tensor, int,int]]],  
        target: Dict[any,torch.Tensor],
        percentile: float = 0.3
    ) -> List[int]:

        assert isinstance(data, dict), f"Expected dict, got {type(data)}"
        assert all(isinstance(sublist, List) for sublist in data.values()), "Secondarystructure type error"
        assert all(isinstance(item, Tuple) for sublist in data.values() for item in sublist), "Abnormal element structure"
        
        total_samples = sum(len(sublist) for sublist in data.values())  
        
        # target = torch.tensor(target)
        features = torch.empty((total_samples, *target.shape), dtype=torch.float32)
        # features = torch.empty((total_samples, len(target)), dtype=torch.float32)
        idx_list = torch.empty(total_samples, dtype=torch.long)
        cls_list = torch.empty(total_samples, dtype=torch.long)
        # target_set = set(noise)
        
        ptr = 0

        for sublist in data.values():  
            if len(sublist) == 0:  
              continue
            sub_len = len(sublist)
            features[ptr:ptr+sub_len] = torch.stack([feat for feat, _ ,_ in sublist])
            idx_list[ptr:ptr+sub_len] = torch.tensor([idx for _, idx,_ in sublist])
            cls_list[ptr:ptr+sub_len] = torch.tensor([cls for _,_,cls in sublist])
            ptr += sub_len

        distances = torch.norm(features - target, p=1, dim=1)
        
        idx_arr = np.array(idx_list)
        
        
        
        # selected_mask = (distances <= threshold)
        output_dir = "./protopicture"
        os.makedirs(output_dir, exist_ok=True)


        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{output_dir}/tsneguessprototypes_{timestamp}.png"

        # mask = selected_mask.clone() if torch.is_tensor(idx_list) else selected_mask.copy()
        self.visualize_and_save(features, cls_list, target,
                      threshold=12,
                      save_path=filename,
                      dpi=300,
                      figsize=(12, 9))

        
    
    def collect_top_distances11(
        self,
        data: Dict[any, List[Tuple[torch.Tensor, int]]],
        target1: torch.Tensor,  
        target2: torch.Tensor,   
        percentile: float = 10
    ) -> List[int]:
        
        assert isinstance(data, dict), f"Expected dict, got {type(data)}"
        assert all(isinstance(sublist, list) for sublist in data.values()), "Secondarystructure type error"
        assert all(isinstance(item, tuple) for sublist in data.values() for item in sublist), "Abnormal element structure"

       
        total_samples = sum(len(sublist) for sublist in data.values())  
        target1 = torch.tensor(target1)
        target2 = torch.tensor(target2)
       
        features = torch.empty((total_samples, *target1.shape), dtype=torch.float32) 
        idx_list = torch.empty(total_samples, dtype=torch.long)
        
       
        ptr = 0
        for sublist in data.values():
            if not sublist:  
                continue
            sub_len = len(sublist)
            features[ptr:ptr+sub_len] = torch.stack([feat for feat, _ in sublist])
            idx_list[ptr:ptr+sub_len] = torch.tensor([idx for _, idx in sublist])
            ptr += sub_len
        

        
        # dist1 = torch.norm(features - target1, p=1, dim=1)

        # dist2 = torch.norm(features - target2, p=1, dim=1)

        # 
        features_norm=features
        # target1_norm = F.normalize(target1, p=2, dim=0) 
        
        # target2_norm = F.normalize(target2, p=2, dim=0)  
        target1_norm = target1
        target2_norm = target2    


        cos_sim1 = F.cosine_similarity(features_norm, target1_norm.unsqueeze(0), dim=1)
        cos_sim2 = F.cosine_similarity(features_norm, target2_norm.unsqueeze(0), dim=1)



        dist1 = 1 - cos_sim1
        dist2 = 1 - cos_sim2
        

        distances = torch.minimum(dist1, dist2)

        k = 1 + round(0.01 * percentile * (distances.numel() - 1))
        threshold = distances.kthvalue(k).values
        return idx_list[distances <= threshold].tolist()

    def aggregate_parameters_(self, class_partial):
        assert (self.selected_users is not None and len(self.selected_users) > 0)
        
        param_dict = {}
        for name, param in self.model.named_parameters():
            param_dict[name] = torch.zeros_like(param.data)
        
        total_train = 0
        for user in self.selected_users:
            total_train += user.train_samples # length of the train data for weighted importance
        
        param_weight_sum = {}
        for user in self.selected_users:
            for name, param in user.model.named_parameters():
                if ('fc_classifier' in name and class_partial):
                    class_available = torch.Tensor(user.classes_so_far).long()
                    param_dict[name][class_available] += param.data[class_available] * user.train_samples / total_train
                    
                    add_weight = torch.zeros([param.data.shape[0]]).cuda()
                    add_weight[class_available] = user.train_samples / total_train
                else:
                    param_dict[name] += param.data * user.train_samples / total_train
                    add_weight = user.train_samples / total_train
                
                if name not in param_weight_sum.keys():
                    param_weight_sum[name] = add_weight
                else:
                    param_weight_sum[name] += add_weight
                
        for name, param in self.model.named_parameters():

            if 'fc_classifier' in name and class_partial:
                valid_class = (param_weight_sum[name]>0)
                weight_sum = param_weight_sum[name][valid_class]
                if 'weight' in name:
                    weight_sum = weight_sum.view(-1, 1)
                param.data[valid_class] = param_dict[name][valid_class]/weight_sum
            else:
                param.data = param_dict[name]/param_weight_sum[name]

    def add_parameters(self, user, ratio, partial=False):
        if partial:
            for server_param, user_param in zip(self.model.get_shared_parameters(), user.model.get_shared_parameters()):
                server_param.data = server_param.data + user_param.data.clone() * ratio
        else:
            # replace all!
            for server_param, user_param in zip(self.model.parameters(), user.model.parameters()):
                server_param.data = server_param.data + user_param.data.clone() * ratio

    def rebuild_indexes(self,train_data):
        
        updated_data = []
        
        for  idx, samples in enumerate(train_data):
            
            
            
               
            if len(samples) < 4:
                print(len(samples))
                raise ValueError(f"insufficient length of tuple")
                
            
            new_item = (*samples[:3], idx,samples[4])
            updated_data.append(new_item)
            
            
        
        return updated_data
    
    def visualize_and_save(self,features_list, 
                     class_labels, 
                     prototype, 
                     
                     
                     threshold,
                     save_path="visualization.png",  
                     dpi=200,                       
                     figsize=(10, 8)):

        
        features = np.array(features_list)
        
       
        prototype = np.array(prototype).reshape(1, -1)
        print("Features shape:", features.shape) 
        print("Prototype shape:", prototype.shape)
        
       
        combined = np.vstack([features, prototype])

        combined = StandardScaler().fit_transform(combined)
        embedder = TSNE(n_components=2, 
                           perplexity=30, 
                           metric='euclidean',
                           init='pca')
        low_dim = embedder.fit_transform(combined)
        features_ld = low_dim[:-1]
        proto_ld = low_dim[-1:]
        # pca = PCA(n_components=2)
        # pca.fit(combined)
        

        # features_pca = pca.transform(features)
        # proto_pca = pca.transform(prototype)
        

        unique_classes = np.unique(class_labels)
        cmap = colormaps['tab10'].resampled(len(unique_classes))  
        class_colors = {cls: cmap(i) for i, cls in enumerate(unique_classes)}
        

        # distances = np.linalg.norm(features - prototype, axis=1)
        # selected_mask = distances <= threshold
        

        plt.figure(figsize=figsize, dpi=dpi)
        ax = plt.gca()
        print("features_pca shape:", features_ld.shape)  
        # print("unselected shape:", unselected.shape)
        # features_pca = features_pca.T 
        print('uniqclass',unique_classes)

        for cls in unique_classes:
            cls_mask = np.array(class_labels) == cls
            unselected = cls_mask 
           
            selected = cls_mask 
           
            
            ax.scatter(features_ld[unselected, 0], features_ld[unselected, 1],
                    c=[class_colors[cls]], alpha=0.4, edgecolors='none', s=40)
            
            ax.scatter(features_ld[selected, 0], features_ld[selected, 1],
                    c=[class_colors[cls]], alpha=0.8, edgecolors='black',
                    linewidths=1.2, s=60)
            
            # ax.scatter(features_ld[false, 0], features_ld[false, 1],
            #         c=[class_colors[cls]],  marker='^',s=50, edgecolors='black', linewidths=1.5, zorder=10)
            # ax.scatter(features_ld[right, 0], features_ld[right, 1],
            #         c=[class_colors[cls]],  marker='s',s=50, edgecolors='black', linewidths=1.5, zorder=10)
            

        ax.scatter(proto_ld[0, 0], proto_ld[0, 1], c='red', 
                marker='*', s=400, edgecolors='black', linewidths=1.5, zorder=10)
        

        legend_elements = [
            plt.Line2D([0], [0], marker='*', color='w', label='Prototype',
                    markerfacecolor='red', markersize=15, markeredgecolor='black'),
        ]
        for cls in unique_classes:
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w', label=f'{cls} - Selected',
                        markerfacecolor=class_colors[cls], markersize=10, 
                        markeredgecolor='black', alpha=0.8)
            )
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w', label=f'{cls} - Unselected',
                        markerfacecolor=class_colors[cls], markersize=10,
                        alpha=0.4)
            )
        ax.legend().set_visible(False)
        # ax.legend(handles=legend_elements, loc='best', fontsize=9)
        

        plt.title(f'Feature Visualization (Threshold: {threshold})', pad=15)
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.grid(alpha=0.2)
        plt.tight_layout()
        

        plt.savefig(save_path, bbox_inches='tight', dpi=dpi)
        plt.close()  

    def cluster_features(self,features, 
                        n_clusters=3, 
                        auto_detect=False, 
                        max_clusters=5, 
                        visualize=True, 
                        save_path=None):

        
        features = StandardScaler().fit_transform(features)
        
        
        if auto_detect:
            best_score = -1
            best_n = 2
            for n in range(2, max_clusters+1):
                model = KMeans(n_clusters=n, n_init=10).fit(features)
                score = silhouette_score(features, model.labels_)
                if score > best_score:
                    best_score = score
                    best_n = n
            n_clusters = best_n
            print(f"cluster num: {best_n} (score: {best_score:.2f})")
        
        
        kmeans = KMeans(n_clusters=n_clusters, n_init=10).fit(features)
        centers = kmeans.cluster_centers_
        
        
        if visualize:
            if not save_path:
                raise ValueError("need to define save_path")
                
            
            pca = PCA(n_components=2)
            points_2d = pca.fit_transform(features)
            centers_2d = pca.transform(centers)
            
            plt.figure(figsize=(10, 8))
            colors = plt.cm.get_cmap('tab10', n_clusters)
            

            for i in range(n_clusters):
                mask = kmeans.labels_ == i
                plt.scatter(points_2d[mask, 0], points_2d[mask, 1],
                        c=[colors(i)], alpha=0.6, label=f'Cluster {i+1}')
            

            plt.scatter(centers_2d[:, 0], centers_2d[:, 1],
                    c='red', marker='X', s=200, 
                    edgecolors='black', linewidths=1,
                    label='Centers')
            
            plt.title(f'Feature Clustering ({n_clusters} clusters)')
            if auto_detect:
                plt.title += f"\nSilhouette: {best_score:.2f}"
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
        

        return {
            'centers': centers,
            'labels': kmeans.labels_,
            'silhouette': best_score if auto_detect else None,
            'best_n': n_clusters if auto_detect else None
        }
   

    def calculate_distance(self,target, other):
        
        target_norm = F.normalize(target, p=2, dim=0)
        other_norm = F.normalize(other, p=2, dim=0)
        cos_sim = F.cosine_similarity(other_norm, target_norm.unsqueeze(0), dim=1)
        return 1 - cos_sim.mean()
    
    def collect_top_distancesscore(
        self,
        
        features,
        target,
        idx_list
        ,
        percentile
       
    ):
        
        features = features.float()
        target = target.float()

        
        A_norm = (features ** 2).sum(dim=1, keepdim=True)            # [n, 1]
        B_norm = (target ** 2).sum(dim=1).unsqueeze(0)             # [1, cls]
        similarity = - (A_norm + B_norm - 2 * features @ target.T)        # [n, cls]

        proto_scores = F.softmax(similarity, dim=1)           # [n, cls]

        return proto_scores
    
    def find_shared_similarity(self, prop1, prop2):

  
        prop1 = prop1 + 1e-9
        prop2 = prop2 + 1e-9
        

        wasserstein_dist = self._compute_wasserstein_distance(prop1, prop2)
        global_sim = torch.exp(-wasserstein_dist)
        

        rank_weights = self._compute_geometric_rank_weights(prop1, prop2)
        

        class_scores = global_sim * rank_weights
        
        self_class1 = torch.argmax(prop1)
        self_class2 = torch.argmax(prop2)
        class_scores[self_class1] = 0
        class_scores[self_class2] = 0

        if torch.max(class_scores) > 0:
            threshold = torch.quantile(class_scores[class_scores > 0], 0.75)
            significant_classes = torch.where(class_scores > threshold)[0]
        else:
            significant_classes = torch.tensor([], dtype=torch.long)
        
        return significant_classes.tolist()


    def _compute_wasserstein_distance(self,p, q):
        
        sorted_p, _ = torch.sort(p)
        sorted_q, _ = torch.sort(q)
        return torch.mean(torch.abs(sorted_p - sorted_q))


    def _compute_geometric_rank_weights(self,p, q):
        
        
        ranks_p = torch.argsort(torch.argsort(p, descending=True))
        ranks_q = torch.argsort(torch.argsort(q, descending=True))
        
        weights_p = torch.exp(-0.5 * ranks_p.float())
        weights_q = torch.exp(-0.5 * ranks_q.float())
        
        
        return torch.sqrt(weights_p * weights_q)

    
    def rank_agreement(self,prop1, prop2, min_rank_diff=2):

        
        ranks1 = torch.argsort(torch.argsort(prop1, descending=True))
        ranks2 = torch.argsort(torch.argsort(prop2, descending=True))
        
        
        rank_diff = torch.abs(ranks1 - ranks2)
        
        
        matched = []
        for cls in range(len(prop1)):
            
            if (ranks1[cls] < len(prop1)/2 or ranks2[cls] < len(prop2)/2) and rank_diff[cls] <= min_rank_diff:
                
                if prop1[cls] > 0.05 or prop2[cls] > 0.05:  
                    matched.append(cls)
    
    
        
        return matched


    def relative_advantage_score(self,prop1, prop2):

        eps = 1e-9
        prop1_safe = prop1 + eps
        prop2_safe = prop2 + eps
        

        advantage_values = []
        
        for cls_i in range(len(prop1_safe)):
          
            advantages = torch.sqrt((prop1_safe[cls_i] / prop1_safe) * (prop2_safe[cls_i] / prop2_safe))
            
           
            mask = torch.ones_like(advantages, dtype=torch.bool)
            mask[cls_i] = False
            
          
            mean_advantage = advantages[mask].mean().item()
            advantage_values.append(mean_advantage)
        
        
        advantage_tensor = torch.tensor(advantage_values, device=prop1.device)
        
        
        threshold = advantage_tensor.mean() * 1.2
        dominant_indices = torch.where(advantage_tensor > threshold)[0]
    
        return dominant_indices.tolist()

    def get_confidence_vector(self,proportions, cls_id):
        proportions = proportions.clone()
        proportions[cls_id] = 0  
        non_zero_indices = (proportions > 0).nonzero(as_tuple=True)[0]
        if non_zero_indices.numel() == 0:
            return None, []
        selected = proportions[non_zero_indices]
        normed = selected / selected.sum()  
        return normed, non_zero_indices.tolist()
    
    def _collect_user_features(self, user_id, user_proto):
       
        total_samples = sum(len(sublist) for sublist in user_proto[user_id].values()) 
        features = torch.empty((total_samples, 512), dtype=torch.float32)
        idx_list = torch.empty(total_samples, dtype=torch.long)
        cls_list = torch.empty(total_samples, dtype=torch.long)
        
        ptr = 0
        for proto_source in user_proto:
            for sublist in proto_source[user_id].values():
                if len(sublist) == 0:
                    continue
                sub_len = len(sublist)
                
                features[ptr:ptr+sub_len] = torch.stack([feat for feat, _, _ in sublist]).squeeze()
                idx_list[ptr:ptr+sub_len] = torch.tensor([idx for _, idx, _ in sublist])
                cls_list[ptr:ptr+sub_len] = torch.tensor([cls for _, _, cls in sublist])
                ptr += sub_len
        
        return features, idx_list, cls_list

    def estimate_noise_for_match_class(self, distances, labels, match_cls, class_pair):
        
      
   
        mask_in_pair = (labels == class_pair[0]) | (labels == class_pair[1])
        pair_distances = distances[mask_in_pair]
        pair_labels = labels[mask_in_pair]
        

        dist_to_match = pair_distances[:, match_cls]
        

        mask_other = torch.ones(distances.shape[1], dtype=torch.bool)
        mask_other[match_cls] = False
        other_distances = pair_distances[:, mask_other]
        min_other_dist, _ = torch.min(other_distances, dim=1)
        

        dist_diffs = dist_to_match - min_other_dist
        

        
        data = dist_diffs.cpu().numpy().reshape(-1, 1)
        

        gmm = GaussianMixture(n_components=2, random_state=0)
        gmm.fit(data)
        

        if gmm.means_[0] < gmm.means_[1]:
            match_component = 0
        else:
            match_component = 1
        

        match_probs = gmm.predict_proba(data)[:, match_component]
        match_ratio = match_probs.mean()

        if match_ratio<0.5:
           match_ratio=1-match_ratio
        

        return 1 - match_ratio

    
    

    def collect_user_features_split(self,user_id, user_proto, user_proto_nbuffer):
        
        total_len_0 = sum(len(v) for v in user_proto[user_id].values())
        features0 = torch.zeros((total_len_0, 512))
        idx_list0 = torch.zeros(total_len_0, dtype=torch.long)
        cls_list0 = torch.zeros(total_len_0, dtype=torch.long)

        ptr = 0
        for sublist in user_proto[user_id].values():
            if len(sublist) == 0:
                continue
            sub_len = len(sublist)

            features0[ptr:ptr+sub_len] = torch.stack([feat for feat, _, _ in sublist]).squeeze()
            idx_list0[ptr:ptr+sub_len] = torch.tensor([idx for _, idx, _ in sublist])
            cls_list0[ptr:ptr+sub_len] = torch.tensor([cls for _, _, cls in sublist])
            ptr += sub_len

       
        total_len_1 = sum(len(v) for v in user_proto_nbuffer[user_id].values())
        features1 = torch.zeros((total_len_1, 512))
        idx_list1 = torch.zeros(total_len_1, dtype=torch.long)
        cls_list1 = torch.zeros(total_len_1, dtype=torch.long)

        ptr = 0
        for sublist in user_proto_nbuffer[user_id].values():
            if len(sublist) == 0:
                continue
            sub_len = len(sublist)

            features1[ptr:ptr+sub_len] = torch.stack([feat for feat, _, _ in sublist]).squeeze()
            idx_list1[ptr:ptr+sub_len] = torch.tensor([idx for _, idx, _ in sublist])
            cls_list1[ptr:ptr+sub_len] = torch.tensor([cls for _, _, cls in sublist])
            ptr += sub_len

        return (features0, idx_list0, cls_list0), (features1, idx_list1, cls_list1)



    def analyze_user_class_groups_anylen(
        self,
        user_id,
        user,
        user_proto,
        user_proto_nbuffer,
        prototypes,
        classnum,
        topk_match=3,
        eps=1e-8,
    ):


        (features_clean, idx_clean, cls_clean), (features_noisy, idx_noisy, cls_noisy) = \
            self.collect_user_features_split(user_id, user_proto, user_proto_nbuffer)


        if features_clean is None or features_clean.numel() == 0:
            features_clean = torch.empty((0, 512), device=cls_clean.device if cls_clean is not None else 'cpu')
            idx_clean = torch.empty((0,), dtype=torch.long, device=features_clean.device)
            cls_clean = torch.empty((0,), dtype=torch.long, device=features_clean.device)
        if features_noisy is None or features_noisy.numel() == 0:
            features_noisy = torch.empty((0, 512), device=cls_noisy.device if cls_noisy is not None else 'cpu')
            idx_noisy = torch.empty((0,), dtype=torch.long, device=features_noisy.device)
            cls_noisy = torch.empty((0,), dtype=torch.long, device=features_noisy.device)


        # prototypes: [num_classes, 512]  (list/np/torch 都行，这里统一成 tensor)
        target = torch.as_tensor(prototypes, device=features_clean.device if features_clean.numel() else
                                        (features_noisy.device if features_noisy.numel() else 'cpu'),
                                dtype=torch.float32)

        def compute_sqeuclidean(feats, target):
            if feats.numel() == 0:
                return torch.empty((0, target.shape[0]), device=target.device)
            return (
                (feats ** 2).sum(dim=1, keepdim=True)
                - 2 * feats @ target.T
                + (target ** 2).sum(dim=1)
            )

        distances_clean = compute_sqeuclidean(features_clean, target)
        distances_noisy = compute_sqeuclidean(features_noisy, target)

        def build_stats(feats, idxs, clses):

            user_stats = {}
            if feats.numel() == 0 or clses.numel() == 0:
                return user_stats

            unique_classes = torch.unique(clses).tolist()
            for cls in unique_classes:
                cls_mask = (clses == cls)
                cls_features = feats[cls_mask]
                cls_idx_list = idxs[cls_mask]

                if cls_features.numel() == 0:
                    continue


                score = self.collect_top_distancesscore(
                    features=cls_features,
                    target=target,
                    idx_list=cls_idx_list,
                    percentile=0
                )
                n, num_classes_local = score.shape
                top_classes = torch.argmax(score, dim=1)
                counts = torch.bincount(top_classes, minlength=num_classes_local)
                proportions = counts.float() / max(n, 1)

                user_stats[int(cls)] = {
                    'counts': counts,
                    'proportions': proportions,
                    'total': int(n)
                }
            return user_stats

        stats_all = {
            'clean': build_stats(features_clean, idx_clean, cls_clean),
            'noisy': build_stats(features_noisy, idx_noisy, cls_noisy),
        }

        clean_stats = stats_all['clean']
        noise_stats = stats_all['noisy']


        user_class_group_results = []

        for cls_group in user.timelabels:

            group = list(map(int, list(cls_group)))

            print(f'\n== Group {group} similarity matching and noise analysis')

            class_group_match = {
                "user_id": user_id,
                "class_group": group,
                "total_matched": [],
                "all_match_scores": {},
                "noise_estimates": {},
                "match_scores": {},
                "products": {},
            }


            missing = []
            for c in group:
                if (c not in clean_stats) or (c not in noise_stats):
                    missing.append(c)
            if missing:
                print(f"  The class {missing} is incomplete in the clean/noisy statistics. Therefore, this group is skipped (but the empty results are retained)")
                user_class_group_results.append(class_group_match)
                continue


            total_props = {}
            for c in group:
                total_props[c] = (clean_stats[c]['proportions'] + noise_stats[c]['proportions']) / 2.0


            class_sets = []
            for c in group:
                _, classes_c = self.get_confidence_vector(total_props[c], c)
                class_sets.append(set(map(int, classes_c)))

            shared_classes = set.intersection(*class_sets) if class_sets else set()
            if not shared_classes:
                print("  This group hasno common comparable classes")
                user_class_group_results.append(class_group_match)
                continue

            shared_classes = sorted(list(shared_classes))


            final_scores = torch.ones(len(shared_classes), device=target.device)
            for c in group:
                p = total_props[c][shared_classes].to(target.device)
                p = p / (p.sum() + eps)
                final_scores *= p

            # final_scores = final_scores ** (1 / len(group))

            # TopK
            sorted_scores, sorted_idx = torch.sort(final_scores, descending=True)
            top_classes = [shared_classes[i] for i in sorted_idx[:topk_match].tolist()]

            score_dict = {cls_id: final_scores[i].item() for i, cls_id in enumerate(shared_classes)}

            class_group_match["total_matched"] = top_classes
            class_group_match["all_match_scores"] = {cls_id: score_dict[cls_id] for cls_id in shared_classes}

            print(f"  Matching score top {topk_match}:")
            for rank, cls_id in enumerate(top_classes, 1):
                print(f"    Top {rank}: class {cls_id}，matching score: {score_dict[cls_id]:.6f}")


            group_tensor = torch.tensor(group, device=cls_clean.device if cls_clean.numel() else
                                                (cls_noisy.device if cls_noisy.numel() else target.device),
                                        dtype=torch.long)

            def isin(x, vals):
                
                if x.numel() == 0:
                    return torch.zeros_like(x, dtype=torch.bool)
                return (x[..., None] == vals).any(dim=-1)

            mask_group_clean = isin(cls_clean, group_tensor) if cls_clean.numel() else torch.zeros((0,), dtype=torch.bool, device=target.device)
            mask_group_noisy = isin(cls_noisy, group_tensor) if cls_noisy.numel() else torch.zeros((0,), dtype=torch.bool, device=target.device)

            pair_distances = torch.cat([distances_clean[mask_group_clean], distances_noisy[mask_group_noisy]], dim=0)
            pair_labels = torch.cat([cls_clean[mask_group_clean], cls_noisy[mask_group_noisy]], dim=0)

            if pair_labels.numel() == 0:
                print("  This group is empty in the sample pool and thus cannot estimate the noise ratio.")
                user_class_group_results.append(class_group_match)
                continue

            print("\n  Estimation ofthe proportion of matching-typenoise:")
            for cls_id in top_classes:
                noise_ratio = self.estimate_noise_for_match_class(
                    pair_distances, pair_labels, cls_id, group 
                )
                match_score = score_dict[cls_id]
                product = float(noise_ratio) * float(match_score)

                class_group_match["noise_estimates"][cls_id] = float(noise_ratio)
                class_group_match["match_scores"][cls_id] = float(match_score)
                class_group_match["products"][cls_id] = float(product)

                print(f"    matching class {cls_id}: noise ratio={float(noise_ratio):.2%}, "
                    f"matching score={match_score:.6f}, product={product:.6f}")

            user_class_group_results.append(class_group_match)

        return user_class_group_results, stats_all
    

    def _collect_noiselike_for_group(self, user_proto, target_classes, target_proto, percentile_value):
        # user_proto: dict[class_id -> list[(feat, idx, cls)]]
        # target_classes: List[int]
        # target_proto: Tensor[512]
        # return: List[int] idx list

        target_set = set(target_classes)

        feats_list, idx_list, cls_list = [], [], []
        for cls_label, sublist in user_proto.items():
            if cls_label not in target_set or len(sublist) == 0:
                continue
            feats_list.append(torch.stack([feat for feat, _, _ in sublist]).squeeze())
            idx_list.append(torch.tensor([idx for _, idx, _ in sublist], dtype=torch.long))
            cls_list.append(torch.tensor([cls for _, _, cls in sublist], dtype=torch.long))

        if len(feats_list) == 0:
            return []

        features = torch.cat(feats_list, dim=0)
        idxs = torch.cat(idx_list, dim=0)
        clses = torch.cat(cls_list, dim=0)

        noiselike = []
        for cls in target_classes:  
            mask = (clses == cls)
            if not torch.any(mask):
                continue
            class_noiselike = self.collect_top_distances1(
                features=features[mask],
                target=target_proto,
                idx_list=idxs[mask],
                percentile=percentile_value
            )
            noiselike.extend(class_noiselike)

        return noiselike

    def _relabel_dataset_inplace(self, dataset, idxs, new_label):
        if not idxs:
            return
        new_label = torch.tensor(new_label)

        for idx in idxs:
            if idx < 0 or idx >= len(dataset):
                continue
            item = dataset[idx]
            if isinstance(item, tuple):
                dataset[idx] = (item[0], new_label) + item[2:]
            else:
                item[1] = new_label

    

