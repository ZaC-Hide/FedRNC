import copy
from torch.utils.data import DataLoader
import torch
import glog as logger
import numpy as np
import random
import math

from FL.FLNet.model import FCLModel
from FL.users.userbase import User
from utils.utils import str_in_list
from utils.meter import Meter
from collections import defaultdict
from sklearn.model_selection import train_test_split
eps = 1e-30

class FCLUser(User):
    def __init__(self,
                 args,
                 id,
                 model:FCLModel,
                 train_data,
                 memory,
                 newdata,
                 test_data,
                 label_info,
                 use_adam=False,
                 my_model_name = None,
                 unique_labels=None,
                 classifier_head_list=[]
                ):
        super().__init__(args, id, model, train_data,memory, newdata,test_data, use_adam=use_adam, my_model_name = my_model_name, unique_labels=unique_labels)
        
        self.label_info=label_info
        self.args = args
        # self.k_loss_flow = args.k_loss_flow
        self.classifier_head_list = classifier_head_list
        # self.use_lastflow_x = args.use_lastflow_x
        self.PRE = copy.deepcopy(model)
        self.PRE1 = copy.deepcopy(model)
        self.bestmodel = copy.deepcopy(model)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.PRE.to(device)

        self.cached_samples = []         
        self.M = 50 
        self.cache = []
        self.memsize = 0.5*len(self.train_data)
        self.mem = []        
        self.ema_weights = {}
    @staticmethod
    def sharp_lr_decay_step_min(optimizer, epoch_loss, epoch_idx, init_lr,
                            prev_loss_state, stable_cnt, decay_stage):
        
        THRESHOLD = 0.1     
        PATIENCE  = 1       
        RATIO     = 0.01    
        MAX_STAGE = 2       

        if decay_stage < MAX_STAGE:
            if epoch_loss < THRESHOLD:
                stable_cnt += 1
            else:
                stable_cnt = 0

            if stable_cnt >= PATIENCE:
                decay_stage += 1
                new_lr = init_lr * (RATIO ** decay_stage)
                new_lr = max(new_lr, init_lr * 1e-4)  

                for pg in optimizer.param_groups:
                    pg['lr'] = new_lr

                print(f"[SharpDecay] triggered {decay_stage}/{MAX_STAGE} at epoch {epoch_idx}: lr -> {new_lr:.6f}")
                stable_cnt = 0  

        
        return epoch_loss, stable_cnt, decay_stage



    # ===== EMA over a module (functional) =====
    @staticmethod
    def ema_update_module(ema_weights: dict, module, decay: float = 0.999):

        with torch.no_grad():
           
            for name, param in module.named_parameters():
                if param is None or (not param.is_floating_point()):
                    continue
                val = param.detach()
                if name not in ema_weights:
                    ema_weights[name] = val.clone()
                else:
                    ema_weights[name].mul_(decay).add_(val, alpha=1 - decay)
            
            for name, buf in module.named_buffers():
                if buf is None:
                    continue
                if buf.is_floating_point():
                    
                    key = f"[buf]{name}"
                    ema_weights[key] = buf.detach().clone()
                
        return ema_weights

    @staticmethod
    def ema_apply_module(module, ema_weights: dict):

        with torch.no_grad():
            
            for name, param in module.named_parameters():
                if name in ema_weights:
                    param.copy_(ema_weights[name])
            
            for name, buf in module.named_buffers():
                key = f"[buf]{name}"
                if key in ema_weights and buf.is_floating_point():
                    buf.copy_(ema_weights[key])


    def next_task(self, train,memory, test, label_info = None, if_label = True):
        
        # update last model:
        self.last_copy  = copy.deepcopy(self.model)
        self.last_copy.cuda()
        self.train_copy = copy.deepcopy(train)
        self.if_last_copy = True
        self.PRE = copy.deepcopy(self.model)
        self.memory = memory
        
       
        
        memory_with_source = [(X, y,z,c, 0) for (X, y,z,c,_) in memory]
        # self.cache+= memory_with_source
        self.cache += memory_with_source
        if len(self.cache) > self.args.memsize:
            self.cache = self.balance_cache(self.cache, max_size=self.args.memsize)
        self.newdata = [(X, y, z,c,1) for (X, y,z,c,_) in train]
        

        
        # self.train_data = [(X, y, z,c,1) for (X, y,z,c,_) in train]


        self.train_data =  self.newdata+ self.cache
        # self.train_data =  self.newdata
        random.shuffle(self.train_data)
        print(len(self.train_data))
        self.test_data = test
       
        self.train_samples = len(self.train_data)
        self.test_samples = len(self.test_data)
 
        self.trainloader = DataLoader(self.train_data, self.batch_size, drop_last=True,  shuffle = True)
        self.testloader =  DataLoader(self.test_data, self.batch_size, drop_last=True)
        self.newloader = DataLoader(self.newdata, self.batch_size, drop_last=True, shuffle = True)


        self.testloaderfull = DataLoader(self.test_data, len(self.test_data))
        self.trainloaderfull = DataLoader(self.train_data, len(self.train_data),  shuffle = True)
        self.iter_newloader = iter(self.newloader)
        
        self.iter_trainloader = iter(self.trainloader)
        self.iter_testloader = iter(self.testloader)
        self.memsize = 2*self.train_samples
        
        # update classes_past_task
        self.classes_past_task = copy.deepcopy(self.classes_so_far)
        
        # update classes_so_far
        if if_label:
            self.classes_so_far.extend(label_info['labels'])
            
            self.current_labels.clear()
            self.current_labels.extend(label_info['labels'])
            self.timelabels.append(label_info['labels'])

        self.test_data_so_far_loader.append(DataLoader(self.test_data, 32))

        # update test data for CL: (test per task)        
        self.test_data_per_task.append(self.test_data)
        
        # update class recorder:
        self.current_task += 1
        
        

        return
    
    def sample_selection_JSD(epoch, model1, num_samples, class_name):  
        JS_dist = Jensen_Shannon()
        JSD   = torch.zeros(num_samples)    

        for batch_idx, (inputs, targets, index) in enumerate(eval_loader):
            inputs, targets = inputs.cuda(), targets.cuda()
            batch_size = inputs.size()[0]

            ## Get outputs of both network
            with torch.no_grad():
                out1 = torch.nn.Softmax(dim=1).cuda()(model1(inputs)[1])     
                out2 = torch.nn.Softmax(dim=1).cuda()(model1(inputs)[2])

            out = torch.zeros(out1.size()).cuda()
            out[:, class_name] = out1[:, class_name]
            #print(out)
            _, ind = torch.max(out, 1)
            out_final = torch.zeros(out1.size()).cuda()
            
            for kk in range(out.size()[0]):
                out_final[kk, ind[kk]] = 1
                print(out_final)
                 
            dist = JS_dist(out_final,  F.one_hot(targets, num_classes = args.num_class))
            JSD[int(batch_idx*batch_size):int((batch_idx+1)*batch_size)] = dist
            print(JSD)

        return JSD
    
    def update_PRE(self,global_model, lambda_val, eta=0.01):
        
        q = (1 - lambda_val) / (2 * lambda_val + 1e-8)  
        for s in range(args.pim_iters):  
            for x, y in self.cached_samples:
                
                loss = self.PRE.loss(x, y)
                grad_local = torch.autograd.grad(loss, self.PRE.parameters())
                
                reg_term = q * (self.PRE.parameters() - global_model.parameters())
                
                with torch.no_grad():
                    for p_pim, p_local, p_global in zip(
                        self.PRE.parameters(), grad_local, global_model.parameters()
                    ):
                        p_pim.data -= eta * (p_local + reg_term)
    

    def compute_importance(self):
        
        importance_scores = []
        self.PRE.eval()
        for x, y in self.cached_samples:
            total_score = 0.0
            for p in range(1, args.s_iters + 1):  
                x, y = x.to(device), y.to(device)
                loss = self.PRE.loss(x, y)
                gradients = torch.autograd.grad(loss, self.PRE.parameters(), retain_graph=True)
                grad_norm = sum([g.norm()**2 for g in gradients])  
                total_score += grad_norm / p  
            importance_scores.append(total_score.item())
        
        self.cached_samples = [(x, y, score) for (x, y, _), score in zip(self.cached_samples, importance_scores)]
        
        self.cached_samples.sort(key=lambda x: x[2], reverse=True)
        self.cached_samples = self.cached_samples[:self.M]

    def _init_cache_from_dataset(self):
        
        
        for sample in self.train_data:
            x, y = sample  
            self.cached_samples.append( (x.clone(), y.clone(), 0.0) )
        
        print(len(self.cached_samples[0][0]))
        self.cached_samples = self.cached_samples[:self.M]
    
    

    def balance_cache(self,cache, max_size=500):
        label_to_items = defaultdict(list)

        
        for item in cache:
            label = item[1].item() if hasattr(item[1], 'item') else item[1]
            label_to_items[label].append(item)

        all_labels = list(label_to_items.keys())
        num_classes = len(all_labels)
        target_per_class = max_size // num_classes
        new_cache = []

        
        for label in all_labels:
            items = label_to_items[label]
            if len(items) > target_per_class:
                selected = random.sample(items, target_per_class)
            else:
                selected = items  
            new_cache.extend(selected)

        
        if len(new_cache) < max_size:
            existing_ids = set(id(x) for x in new_cache)
            remaining_items = [item for label in all_labels
                                    for item in label_to_items[label]
                                    if id(item) not in existing_ids]
            
            needed = max_size - len(new_cache)
            if len(remaining_items) > needed:
                new_cache.extend(random.sample(remaining_items, needed))
            else:
                new_cache.extend(remaining_items)

        
        final_count = defaultdict(int)
        for item in new_cache:
            label = item[1].item() if hasattr(item[1], 'item') else item[1]
            final_count[label] += 1

        print("\nafter balance:")
        for label in sorted(final_count.keys()):
            print(f"class{label}: {final_count[label]} sample")

        return new_cache

    def train(
        self,
        glob_iter,
        glob_iter_task,
        global_classifier,
        task,
        prototypes,
        verbose
    ):
        '''
        @ glob_iter: the overall iterations across all tasks
        
        '''
        

        # device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        correct = 0
        sample_num = 0
        cls_meter = Meter()
        self.PRE.to(device)
        self.PRE1.to(device)
        
        importance_score = {}
        score_lst = []
        xlst=[]
        ylst=[]
        all_tensors = []
        totalloss=0

        


        
        
 
        
        
            
            
        noisetotal=0
        for iteration in range(self.local_epochs):
            
            samples = self.get_next_train_batch(count_labels = True)
            x, y= samples['X'].to(device), samples['y'].to(device)
            
            last_classifier = None
            last_flow = None
            if type(self.last_copy)!=type(None):
                last_classifier = self.last_copy.classifier
                last_classifier.eval()
                if self.algorithm=='AFFCL':
                    last_flow = self.last_copy.flow
                    last_flow.eval()

            if self.algorithm=='AFFCL' and self.k_loss_flow>0:
                self.model.classifier.eval()
                self.model.flow.train()
                flow_result = self.model.train_a_batch(
                    x, y,train_flow=True, flow=None, last_flow=last_flow,
                    last_classifier = last_classifier,
                    global_classifier = global_classifier,
                    classes_so_far = self.classes_so_far,
                    classes_past_task = self.classes_past_task,
                    available_labels = self.available_labels,
                    available_labels_past = self.available_labels_past,
                    train_PRE = None)
                cls_meter._update(flow_result, batch_size=x.shape[0])

            flow = None
            if self.algorithm=='AFFCL':
                if self.use_lastflow_x:
                    flow = last_flow
                else:
                    flow = self.model.flow
                    flow.eval()

            self.model.classifier.train()
            self.model.train_a_batch(
                x, y,train_flow=False, flow=flow, last_flow=last_flow,
                last_classifier = last_classifier,
                global_classifier = global_classifier,
                classes_so_far = self.classes_so_far,
                classes_past_task = self.classes_past_task,
                available_labels = self.available_labels,
                available_labels_past = self.available_labels_past,
                prototypes = prototypes,
                train_PRE = None)
           

        

    



    def pretrain(
        self,
        glob_iter,
        glob_iter_task,
        global_classifier,
        task,
        verbose
    ):
        '''
        @ glob_iter: the overall iterations across all tasks
        
        '''
        

        # device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        correct = 0
        sample_num = 0
        cls_meter = Meter()
        # self.PRE.to(device)
        self.PRE1.to(device)
        
        importance_score = {}
        score_lst = []
        xlst=[]
        ylst=[]
        all_tensors = []
        totalloss=0
        noisetotal=0
        # self._init_cache_from_dataset()
        for iteration in range(self.local_epochs):
            
            samples = self.get_next_new_batch(count_labels = True)
           
            x, y,idx = samples['X'].to(device), samples['y'].to(device),samples['idx']
            # if(task!=0):
            #    print(y)
            # print('idx=',idx)
            self.PRE1.classifier.train()
            xlst.append(x)
            ylst.append(y)
            if(task == 8):
                losslist,loss = self.PRE.train_a_batchPRE(
                    x, y, idx,train_flow=False, flow=None,last_flow=None,
                    last_classifier = None,
                    global_classifier = global_classifier,
                    classes_so_far = None,
                    classes_past_task = None,
                    available_labels = None,
                    available_labels_past = None,
                    train_PRE=True,
                    iter=iteration,
                    localepoch=self.local_epochs
                    )
            else:
                
                losslist,loss,noise = self.PRE1.train_a_batchPRE(
                    x, y, idx,train_flow=False, flow=None,last_flow=None,
                    last_classifier = None,
                    global_classifier = global_classifier,
                    classes_so_far = None,
                    classes_past_task = None,
                    available_labels = None,
                    available_labels_past = None,
                    train_PRE=True,
                    iter=iteration,
                    prototypes=[],
                    localepoch=self.local_epochs
                    )
            noisetotal+=noise
            # print(losslist)
            totalloss+=loss
            selected_data = idx[losslist]
            

            new_tensor = selected_data.clone().detach()
            all_tensors.append(new_tensor)

        print('GMMtotal',noisetotal)
        all_tensors = [tensor if tensor.dim() > 0 else tensor.unsqueeze(0) for tensor in all_tensors]
        combined_tensor = torch.cat(all_tensors)

        
        return combined_tensor
    
    def pretest(
        self,
        glob_iter,
        glob_iter_task,
        global_classifier,
        task,
        verbose
    ):
        '''
        @ glob_iter: the overall iterations across all tasks
        
        '''
        

        # device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        correct = 0
        sample_num = 0
        cls_meter = Meter()
        # self.PRE.to(device)
        self.PRE1.to(device)
        
        importance_score = {}
        score_lst = []
        xlst=[]
        ylst=[]
        all_tensors = []
        totalloss=0
        noisetotal=0
        # self._init_cache_from_dataset()
        for iteration in range(self.local_epochs):
            
            samples = self.get_next_pretest_batch(count_labels = True)
           
            x, y,idx = samples['X'].to(device), samples['y'].to(device),samples['idx']
            # if(task!=0):
            #    print(y)
            # print('idx=',idx)
            self.PRE1.classifier.train()
            xlst.append(x)
            ylst.append(y)
            if(task == 8):
                losslist,loss = self.PRE.train_a_batchPRE(
                    x, y, idx,train_flow=False, flow=None,last_flow=None,
                    last_classifier = None,
                    global_classifier = global_classifier,
                    classes_so_far = None,
                    classes_past_task = None,
                    available_labels = None,
                    available_labels_past = None,
                    train_PRE=True,
                    iter=iteration,
                    localepoch=self.local_epochs
                    )
            else:
                
                losslist,loss,noise = self.PRE1.train_a_batchPRE(
                    x, y, idx,train_flow=False, flow=None,last_flow=None,
                    last_classifier = None,
                    global_classifier = global_classifier,
                    classes_so_far = None,
                    classes_past_task = None,
                    available_labels = None,
                    available_labels_past = None,
                    train_PRE=2,
                    iter=iteration,
                    prototypes=[],
                    localepoch=self.local_epochs
                    )
            noisetotal+=noise

            totalloss+=loss
            selected_data = idx[losslist]
            

            new_tensor = selected_data.clone().detach()
            all_tensors.append(new_tensor)

        print('GMMtotal',noisetotal)
        all_tensors = [tensor if tensor.dim() > 0 else tensor.unsqueeze(0) for tensor in all_tensors]
        combined_tensor = torch.cat(all_tensors)
        print('deletenum：',len(combined_tensor))
        print('epochloss=',totalloss)
        
        return combined_tensor
    
    def extract(
        self,
        glob_iter,
        glob_iter_task,
        global_classifier,
        task,
        verbose
    ):
        '''
        @ glob_iter: the overall iterations across all tasks
        
        '''
        

        # device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        correct = 0
        sample_num = 0
        cls_meter = Meter()
        # self.PRE.to(device)
        self.PRE1.to(device)
        merged = defaultdict(list)
        importance_score = {}
        score_lst = []
        xlst=[]
        ylst=[]
        all_tensors = []
        totalloss=0
        # self._init_cache_from_dataset()
        for iteration in range(self.local_epochs*(task+1)):
            
            samples = self.get_next_train_batch(count_labels = True)
           
            x, y,idx = samples['X'].to(device), samples['y'].to(device),samples['idx']
            # if(task!=0):
            #    print(y)
            # print('idx=',idx)
            self.PRE1.classifier.train()
            xlst.append(x)
            ylst.append(y)
            
                
            proto = self.model.train_a_batchPRE(
                x, y, idx,train_flow=False, flow=None,last_flow=None,
                last_classifier = None,
                global_classifier = global_classifier,
                classes_so_far = None,
                classes_past_task = None,
                available_labels = None,
                available_labels_past = None,
                prototypes=[],
                train_PRE=False,
                iter=iteration,
                
                localepoch=self.local_epochs
                )
            
            
            
            
            for k, v in proto.items():
                if isinstance(v, (list, tuple, set)):
                    merged[k].extend(v)
                else:
                    merged[k].append(v)
            
            
        
        # prototypes = torch.zeros(num_classes, features_dict[0][0].shape[0])
        # for cls in range(num_classes):
        #     prototypes[cls] = torch.stack(features_dict[cls]).mean(dim=0)
        
        return merged
    
    def extract1(
        self,
        glob_iter,
        glob_iter_task,
        global_classifier,
        task,
        verbose
    ):
        '''
        @ glob_iter: the overall iterations across all tasks
        
        '''
        

        # device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        correct = 0
        sample_num = 0
        cls_meter = Meter()
        # self.PRE.to(device)
        self.PRE1.to(device)
        merged = defaultdict(list)
        importance_score = {}
        score_lst = []
        xlst=[]
        ylst=[]
        all_tensors = []
        totalloss=0
        # self._init_cache_from_dataset()
        for iteration in range(self.local_epochs*(task+1)):
            
            samples = self.get_next_ex_batch(count_labels = True)
           
            x, y,idx = samples['X'].to(device), samples['y'].to(device),samples['idx']
            
            # if(task!=0):
            #    print(y)
            # print('idx=',idx)
            self.PRE1.classifier.train()
            xlst.append(x)
            ylst.append(y)
            
                
            proto = self.model.train_a_batchPRE(
                x, y, idx,train_flow=False, flow=None,last_flow=None,
                last_classifier = None,
                global_classifier = global_classifier,
                classes_so_far = None,
                classes_past_task = None,
                available_labels = None,
                available_labels_past = None,
                prototypes = [],
                train_PRE=False,
                iter=iteration,
                localepoch=self.local_epochs
                )
            
            
            
            
            for k, v in proto.items():
                if isinstance(v, (list, tuple, set)):
                    merged[k].extend(v)
                else:
                    merged[k].append(v)
            
            
        

        
        return merged
    
    def stream_merge(existing_dict, new_dict):
        for k, v in new_dict.items():
            if isinstance(v, (list, tuple, set)):
                existing_dict[k].extend(v)
            else:
                existing_dict[k].append(v)
        return existing_dict


    def set_parameters(self, model, beta=1,mode='save', file_path=None):
        '''
        self.model: old user model
        model: the global model on the server (new model)
        '''

        if mode == 'load':
            state_dict = torch.load(file_path)
            for (name1, old_param), (name3, local_param) in zip(
                self.model.named_parameters(), self.local_model_name):
                if name1 in state_dict:
                    old_param.data.copy_(state_dict[name1])
                    local_param.data.copy_(state_dict[name1])
            return
    
        for (name1, old_param), (name2, new_param), (name3, local_param) in zip(
                self.model.named_parameters(), model.named_parameters(), self.local_model_name):
            assert name1==name2==name3
            if (self.algorithm=='AFFCL') and (self.classifier_global_mode=='head') and \
                    ('classifier' in name1) and (not str_in_list(name1, self.classifier_head_list)):
                continue
            elif (self.algorithm=='AFFCL') and (self.classifier_global_mode=='extractor') and \
                    ('classifier' in name1) and (str_in_list(name1, self.classifier_head_list)):
                continue
            elif (self.algorithm=='AFFCL') and (self.classifier_global_mode=='none') and 'classifier' in name1:
                continue
            else:
                if beta == 1:
                    old_param.data = new_param.data.clone()
                    local_param.data = new_param.data.clone()
                else:
                    old_param.data = beta * new_param.data.clone() + (1 - beta)  * old_param.data.clone()
                    local_param.data = beta * new_param.data.clone() + (1-beta) * local_param.data.clone()
        if mode == 'save':
            torch.save({name: param.data for name, param in self.model.named_parameters()}, file_path)



    def test_all_(self, personal=False, matrix=False):
        model = self.model.classifier
        # model = copy.deepcopy(self.model.classifier)
        
        # self.ema_apply_module(model, self.ema_weights)
        model.cuda()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.eval()

        predicts = []
        labels = []

        task_losses = []
        task_accs = []
        task_samples = []
        task_class_accs = []  

        for test_loader in self.test_data_so_far_loader:
            loss = 0
            test_correct = 0
            num_samples = 0

            
            class_correct = {}  # {class_id: correct_count}
            class_total = {}  # {class_id: total_count}
            if self.args.dataset =='EMNIST-Letters':
                for x, y,_ in test_loader:
                    x = x.to(device)
                    y = y.to(device)

                    # p, _, _ = model(x)
                    p, _, _= model(x)

                    
                    loss += self.model.classify_criterion(torch.log(p + eps), y).item()  
                    
                    predicted = torch.argmax(p, dim=1)

                   
                    test_correct += (torch.sum(predicted == y)).item()
                    num_samples += y.shape[0]

                    
                    for label in torch.unique(y):  
                        label = label.item()
                        class_correct[label] = class_correct.get(label, 0) + torch.sum((predicted == y) & (y == label)).item()
                        class_total[label] = class_total.get(label, 0) + torch.sum(y == label).item()

                    if matrix:  
                        predicts += predicted.cpu().tolist()
                        labels += y.cpu().tolist()
            else:
                for x, y in test_loader:
                    x = x.to(device)
                    y = y.to(device)

                    # p, _, _ = model(x)
                    p, _, _= model(x)

                    
                    loss += self.model.classify_criterion(torch.log(p + eps), y).item()  

                    
                    predicted = torch.argmax(p, dim=1)

                   
                    test_correct += (torch.sum(predicted == y)).item()
                    num_samples += y.shape[0]

                    
                    for label in torch.unique(y):  
                        class_correct[label] = class_correct.get(label, 0) + torch.sum((predicted == y) & (y == label)).item()
                        class_total[label] = class_total.get(label, 0) + torch.sum(y == label).item()

                    if matrix:  
                        predicts += predicted.cpu().tolist()
                        labels += y.cpu().tolist()

            
            task_losses.append(loss / num_samples)
            task_accs.append(float(test_correct) / num_samples)
            task_samples.append(num_samples)

            
            class_accs = {cls: class_correct[cls] / class_total[cls] for cls in class_correct.keys()}
            task_class_accs.append(class_accs)  
            print(f"task_class_accs: {task_class_accs}")
        if matrix:
            return task_accs, task_losses, task_samples, task_class_accs, predicts, labels
        else:
            return task_accs, task_losses, task_samples, task_class_accs

    

        