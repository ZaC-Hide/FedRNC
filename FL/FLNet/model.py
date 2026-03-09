from torch import nn
import torch
from torch import optim
import glog as logger
import numpy as np
import torch.nn.functional as F
import copy
import math 

from sklearn.mixture import GaussianMixture
from FL.FLNet.classify_net import S_ConvNet, Resnet_plus,ResNet_18


from torch.nn import functional as F

from utils.utils import myitem

eps = 1e-30

class NegEntropy(object):
    def __call__(self,probs):
        
        return torch.mean(torch.sum(probs.log()*probs, dim=1))
conf_penalty = NegEntropy()

def MultiClassCrossEntropy(logits, labels, T):
    logits = torch.pow(logits+eps, 1/T)
    logits = logits/(torch.sum(logits, dim=1, keepdim=True)+eps)
    labels = torch.pow(labels+eps, 1/T)
    labels = labels/(torch.sum(labels, dim=1, keepdim=True)+eps)

    outputs = torch.log(logits+eps)
    outputs = torch.sum(outputs * labels, dim=1, keepdim=False)
    outputs = -torch.mean(outputs, dim=0, keepdim=False)
    return outputs


class LogitAdjust(nn.Module):
    def __init__(self, cls_num_list, tau=1, weight=None):
        super(LogitAdjust, self).__init__()
        cls_num_list = torch.tensor(cls_num_list, dtype=torch.float32, device='cuda')
        cls_p_list = cls_num_list / cls_num_list.sum()
        
        m_list = tau * torch.log(cls_p_list)
        self.m_list = m_list.view(1, -1)
        #print("self.m_list:", self.m_list)
        self.weight = weight

    def forward(self, x, target):

        #print("x:", x)
        x_m = x + self.m_list

        loss = F.cross_entropy(x_m, target, weight=self.weight)
        

        softmax_output = F.softmax(x_m, dim=1)
        
        return loss, softmax_output

    
    

class FCLModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        
        beta1 = args.beta1
        beta2 = args.beta2
        weight_decay = args.weight_decay
        lr = args.lr
        prelr_adam = args.prelr_adam
        prelr_sgd = args.prelr_sgd
        # flow_lr = args.flow_lr
        c_channel_size = args.c_channel_size
        dataset = args.dataset

        self.algorithm = args.algorithm

        # self.k_loss_flow = args.k_loss_flow
        # self.k_kd_global_cls = args.k_kd_global_cls
        # self.k_kd_last_cls = args.k_kd_last_cls
        # self.k_kd_feature = args.k_kd_feature
        # self.k_kd_output = args.k_kd_output
        # self.k_flow_lastflow = args.k_flow_lastflow

        # self.flow_explore_theta = args.flow_explore_theta
        # self.fedprox_k = args.fedprox_k

        self.classify_criterion = nn.NLLLoss()
        self.classify_criterion_noreduce = nn.NLLLoss(reduction='none')
        self.ema_weights={}
        self.flow = None
        if 'EMNIST-Letters' in dataset:
            # self.xa_shape=[128, 4, 4]
            self.xa_shape=[512]
            self.num_classes = 26
            self.classifier = S_ConvNet(28, 1, c_channel_size, xa_dim=int(np.prod(self.xa_shape)), num_classes=self.num_classes)

        elif dataset=='CIFAR100' or dataset=='CIFAR100N':
            self.xa_shape=[512]
            self.num_classes = 100
            self.classifier = Resnet_plus(64, xa_dim=int(np.prod(self.xa_shape)), num_classes=self.num_classes)
            # self.classifier = S_ConvNet(32, 3, c_channel_size, xa_dim=int(np.prod(self.xa_shape)), num_classes=self.num_classes)


                
        elif dataset=='imagenet':
            self.xa_shape=[512]
            self.num_classes = 200
            self.classifier = Resnet_plus(32, xa_dim=int(np.prod(self.xa_shape)), num_classes=self.num_classes)
            # self.classifier = S_ConvNet(32, 3, c_channel_size, xa_dim=int(np.prod(self.xa_shape)), num_classes=self.num_classes)
            

        # self.classifier_optimizer = optim.Adam(
        #     self.classifier.parameters(),
        #     lr=lr, weight_decay=weight_decay, betas=(beta1, beta2),
        # )

        # self.classifier_optimizer=torch.optim.SGD(self.classifier.parameters(),lr=0.01, momentum=0.9,weight_decay=0.0001)
        self.classifier_optimizer = torch.optim.SGD(
                    self.classifier.parameters(),
                    lr=lr,                 
                    momentum=0.9,            
                    weight_decay=5e-4,       
                    nesterov=True            
                )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.classifier_optimizer, T_max=200)

        # parameters_fb = [a[1] for a in filter(lambda x: 'fc2' in x[0], self.classifier.named_parameters())]
        # self.classifier_fb_optimizer = optim.Adam(
        #     parameters_fb, lr=lr, weight_decay=weight_decay, 
        #     betas=(beta1, beta2),
        # )
        if args.dataset =='EMNIST-Letters':
            self.pre_optimizer = optim.Adam(
                self.classifier.parameters(),
                lr=prelr_adam, weight_decay=weight_decay, betas=(beta1, beta2),
            )
        else:
            self.pre_optimizer = torch.optim.SGD(
                        self.classifier.parameters(),
                        lr=prelr_sgd,                 
                        momentum=0.9,            
                        weight_decay=5e-4,       
                                
                    )

        # self.pre_optimizer=torch.optim.SGD(self.classifier.parameters(),lr=0.001, momentum=0.9,weight_decay=0)


        class_params = sum(p.numel() for p in self.classifier.parameters())

        flow_params = 0
        logger.info("Classifier model has %.3f M parameters; Flow model has %.3f M parameters", class_params / 1e6, flow_params / 1.0e6)

    def to(self, device):
        self.classifier.to(device)

        return self

    def parameters(self):
        for param in  self.classifier.parameters():
            yield param
       

    def named_parameters(self):
        for name, param in self.classifier.named_parameters():
            yield 'classifier.'+name, param
        

    def get_1d_nflow_model(self,
                        feature_dim, 
                        hidden_feature, 
                        context_feature,
                        num_layers):
        transforms = []
        
        for l in range(num_layers):
            assert num_layers//2>1
            if l < num_layers//2:
                transforms.append(ReversePermutation(features=feature_dim))
            else:
                transforms.append(RandomPermutation(features=feature_dim))
            
            mask = (torch.arange(0, feature_dim)>=(feature_dim//2)).float()
            # net_func = lambda in_d, out_d: MLP(in_shape=[in_d], out_shape=[out_d],
            #                                     hidden_sizes=[hidden_feature]*3, activation=F.leaky_relu)
            net_func = lambda in_d, out_d: ResidualNet(in_features=in_d, out_features=out_d,
                                                hidden_features=hidden_feature, context_features=context_feature,
                                                num_blocks=2, activation=F.leaky_relu, dropout_probability=0)
            transforms.append(AffineCouplingTransform(mask=mask, transform_net_create_fn=net_func))
        
        transform = CompositeTransform(transforms)
        base_dist = StandardNormal(shape=[feature_dim])
        flow = Flow(transform, base_dist)
        return flow

    def train_a_batch(self,
                        x, y,
                        train_flow,
                        flow,
                        last_flow,
                        last_classifier,
                        global_classifier,
                        classes_so_far,
                        classes_past_task,
                        available_labels,
                        prototypes,
                        train_PRE,
                        available_labels_past,
                        
                        ):
        
        # ===================
        # 1. prediction loss
        # ====================
        
        if train_PRE:
            return self.train_a_batch_PREclassifier(x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels,iter,localepoch)
        
        if not train_flow:
            return self.train_a_batch_classifier(x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels,prototypes)
       #else:
            #return self.train_a_batch_flow(x, y, last_flow, classes_so_far, available_labels_past)

    def train_a_batchPRE(self,
                        x, y,idx,
                        train_flow,
                        flow,
                        last_flow,
                        last_classifier,
                        global_classifier,
                        classes_so_far,
                        classes_past_task,
                        available_labels,
                        prototypes,
                        train_PRE,
                        available_labels_past,
                        iter,
                        localepoch
                        ):
        
        # ===================
        # 1. prediction loss
        # ====================
        
        if train_PRE:
            return self.train_a_batch_PREclassifierwithguess(x, y, idx,flow, last_classifier, global_classifier, classes_past_task, available_labels)
        
        else:
            return self.getclsproto_PREclassifier(x, y,idx, flow, last_classifier, global_classifier, classes_past_task, available_labels,iter,localepoch,prototypes)
       #else:
            #return self.train_a_batch_flow(x, y, last_flow, classes_so_far, available_labels_past)

    def sample_from_flow(self, flow, labels, batch_size):
        label = np.random.choice(labels, batch_size)
        class_onehot = np.zeros((batch_size, self.num_classes))
        class_onehot[np.arange(batch_size), label] = 1
        class_onehot = torch.Tensor(class_onehot).cuda()
        flow_xa = flow.sample(num_samples=1, context=class_onehot).squeeze(1)
        flow_xa = flow_xa.detach()
        return flow_xa, label, class_onehot

    def probability_in_localdata(self, xa_u, y, prob_mean, flow_xa, flow_label):
        flow_xa_label_set = set(flow_label)
        flow_xa_prob = torch.zeros([flow_xa.shape[0]], device=flow_xa.device)
        for flow_yi in flow_xa_label_set:
            if (y==flow_yi).sum()>0:
                xa_u_yi = xa_u[y==flow_yi]
                xa_u_yi_mean = torch.mean(xa_u_yi, dim=0, keepdim=True)
                xa_u_yi_var = torch.mean((xa_u_yi-xa_u_yi_mean)*(xa_u_yi-xa_u_yi_mean), dim=0, keepdim=True)

                flow_xa_yi = flow_xa[flow_label==flow_yi]
                prob_xa_yi_ = 1/np.sqrt(2*np.pi)*torch.pow(xa_u_yi_var+eps, -0.5)*torch.exp(-torch.pow(flow_xa_yi-xa_u_yi_mean, 2)*torch.pow(xa_u_yi_var+eps, -1)*0.5)
                prob_xa_yi = torch.mean(prob_xa_yi_, dim=1)
                flow_xa_prob[flow_label==flow_yi] = prob_xa_yi
            else:
                flow_xa_prob[flow_label==flow_yi] = prob_mean
        return flow_xa_prob
  
    def forward(self, x, target):
        x_m = x + self.m_list
        return F.cross_entropy(x_m, target, weight=self.weight)  
    
    def train_a_batch_classifier1(self, x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels):
        
        cls_num_list = [0] * self.num_classes 
        for label in y.cpu().numpy():  
            cls_num_list[label] += 1
       
        logit_adjuster = LogitAdjust(cls_num_list, tau=1.0)  

       
        prob_mean = 0.0
        c_loss_flow = 0.0
        kd_loss_flow = 0.0
        flow_xa_prob_mean = 0.0

        softmax_output, xa, logits = self.classifier(x)
        #print("softmax_output ", softmax_output)
        logits = torch.log(softmax_output) - torch.log(softmax_output.sum(dim=1, keepdim=True))

            
        #print("Recovered logits:", logits)
        


        
        loss,softmax_output = logit_adjuster(softmax_output, y)
        #print("softmax_output shape:", softmax_output.shape)
        #print("loss:", loss)
        #print("softmax_outputtr:", softmax_output)
        c_loss_cls = self.classify_criterion(torch.log(softmax_output + eps), y)


        kd_loss_feature, kd_loss_output, kd_loss = 0, 0, 0

        c_loss = c_loss_cls + kd_loss

        correct = (torch.sum(torch.argmax(softmax_output, dim=1) == y)).item()

        self.classifier_optimizer.zero_grad()
        c_loss.backward()
        self.classifier_optimizer.step()

        prob_mean = myitem(prob_mean)
        c_loss_flow = myitem(c_loss_flow)
        kd_loss = myitem(kd_loss)
        kd_loss_flow = myitem(kd_loss_flow)
        kd_loss_feature = myitem(kd_loss_feature)
        kd_loss_output = myitem(kd_loss_output)

        return {'c_loss': c_loss.item(), 'kd_loss': kd_loss, 'correct': correct, 'flow_prob_mean': flow_xa_prob_mean,
                'c_loss_flow': c_loss_flow, 'kd_loss_flow': kd_loss_flow, 'kd_loss_feature': kd_loss_feature, 'kd_loss_output': kd_loss_output} 
          
    def train_a_batch_classifier1(self, x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels):
        

        prob_mean = 0.0
        c_loss_flow = 0.0
        kd_loss_flow = 0.0
        flow_xa_prob_mean = 0.0
        # print(len(x))
        # print(len(x[0]))
        # print(len(x[0][0]))
        # print(len(x[0][0][0]))
        softmax_output, xa, logits = self.classifier(x)
        
        c_loss_cls = self.classify_criterion(torch.log(softmax_output+eps), y)


        kd_loss_feature, kd_loss_output, kd_loss  = 0,0,0

        c_loss = c_loss_cls + kd_loss

        correct = (torch.sum(torch.argmax(softmax_output, dim=1) == y)).item()

        self.classifier_optimizer.zero_grad()
        c_loss.backward()
        # torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), max_norm=1, norm_type='inf')
        #torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5)
        self.classifier_optimizer.step()
         
        prob_mean = myitem(prob_mean)
        c_loss_flow = myitem(c_loss_flow)
        kd_loss = myitem(kd_loss)
        kd_loss_flow = myitem(kd_loss_flow)
        kd_loss_feature = myitem(kd_loss_feature)
        kd_loss_output = myitem(kd_loss_output)

        return {'c_loss': c_loss.item(), 'kd_loss': kd_loss, 'correct': correct, 'flow_prob_mean': flow_xa_prob_mean,
                 'c_loss_flow': c_loss_flow, 'kd_loss_flow': kd_loss_flow, 'kd_loss_feature': kd_loss_feature, 'kd_loss_output': kd_loss_output}
    
    def train_a_batch_PREclassifier(self, x, y,idx, flow, last_classifier, global_classifier, classes_past_task, available_labels,iter,localepoch):
        
        
       
        
        eta = 0.01
        mu = 0.5
        softmax_output, xa, logits = self.classifier(x)
        num_img = x.size(0)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        
        criterion_none = nn.CrossEntropyLoss(reduction='none').to(device)
        losses = criterion_none(logits, y)  
        
        
        criterion_mean = nn.CrossEntropyLoss().to(device)
        c_loss_cls = criterion_mean(logits, y)
        
        
        self.pre_optimizer.zero_grad()
        c_loss_cls.backward(retain_graph=True)
        self.pre_optimizer.step()
        
        
        softmax_output, xa, logits = self.classifier(x)
        
        
        combined_losses = losses.detach()  
        threshold = torch.quantile(combined_losses,0.8)
        high_loss_indices = torch.nonzero(combined_losses >= threshold).squeeze().int()
        
        total_loss = combined_losses.sum()
        return high_loss_indices.tolist(), total_loss
    
    def getclsproto_PREclassifier(self, x, y, idx,flow, last_classifier, global_classifier, classes_past_task, available_labels,iter,localepoch,prototypes):
        
        
        #model_p = copy.deepcopy(self)
        model_p = self
        eta=0.01
        mu=0.5
        softmax_output, xa, logits = self.classifier(x)
        num_img = x.size(0)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        criterion = nn.CrossEntropyLoss().to(device)
        
        
        c_loss_cls = self.classify_criterion(torch.log(softmax_output+eps), y)

        
        
        #     importance_score[i] = importance_score.get(i,0) + (((iter+1)*(math.log(localepoch)+0.5772)))*score_lst[i]
        
        # self.classifier.fc = torch.nn.Identity()  

        
        # prototypes = self.extract_class_prototypes(
        #     self,
        #     x,y,
            
        # )

        num_classes = 200
        
        # print(f'iptscore={importance_score}')             
        self.classifier.eval()
        
       
        features_dict = {i: [] for i in range(num_classes)}
        # print(list(self.classifier._modules.keys()))
        
        features = {}
        def get_features(name):
            def hook(model, input, output):
                features[name] = output.detach()
            return hook
        self.classifier._modules.get('fc2').register_forward_hook(get_features('feat'))
        
        
        with torch.no_grad():
            
                
                softmax_output, xa, logits = self.classifier(x)
                batch_feats = features['feat'].cpu()
                
                # print(batch_feats)
                for i in range(len(y)):
                    cls_idx = y[i].item()      
                    sample_id = idx[i].item()  
                    
                    features_dict[cls_idx].append( (batch_feats[i], sample_id,cls_idx) )
                
                

        # print(features_dict)
        return features_dict


    def extract_class_prototypes(self,x,y, feature_layer='layer4', num_classes=100, device='cuda'):
        num_classes = int(num_classes)  
        print(self.classifier._modules.keys()) 
        # print(f'iptscore={importance_score}')             
        self.classifier.eval()
        
        
        features_dict = {i: [] for i in range(num_classes)}
        
        
        features = {}
        def get_features(name):
            def hook(model, input, output):
                features[name] = output.detach()
            return hook
        self.classifier._modules.get('fc2').register_forward_hook(get_features('feat'))
        
        
        with torch.no_grad():
            
                
                softmax_output, xa, logits = self.classifier(x)
                batch_feats = features['feat'].cpu()
                
                for i in range(len(y)):
                    cls_idx = y[i].item()
                    features_dict[cls_idx].append(batch_feats[i])
        
        
        return features_dict
        

        
        

        
        
    
    def test_PREclassifier(self, x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels,iter,localepoch):
        
        
        JS_dist = Jensen_Shannon()
        JSD   = torch.zeros(num_samples)    

        for batch_idx, (inputs, targets, index) in enumerate(eval_loader):
            inputs, targets = inputs.cuda(), targets.cuda()
            batch_size = inputs.size()[0]
            
            print(index)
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
                #print(out_final)
                            ## make one hot prediction ## 
                # if out[kk,class_name[0]]> out[kk,class_name[1]]:
                #     out[kk,class_name[0]] = 1
                #     out[kk,class_name[1]] = 0
                # else:
                #     out[kk,class_name[0]] = 0
                #     out[kk,class_name[1]] = 1
                # print(ind[kk],out_final[kk,0:ind[kk]+1])

            ## Divergence clculator to record the diff. between ground truth and output prob. dist.  
            dist = JS_dist(out_final,  F.one_hot(targets, num_classes = args.num_class))
            JSD[int(batch_idx*batch_size):int((batch_idx+1)*batch_size)] = dist
            

        return JSD
        #model_p = copy.deepcopy(self)
        model_p = self
        eta=0.01
        mu=0.5
        softmax_output, xa, logits = self.classifier(x)
        num_img = x.size(0)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        criterion = nn.CrossEntropyLoss().to(device)
        
        
        c_loss_cls = self.classify_criterion(torch.log(softmax_output+eps), y)

        
        importance_score = {}

        
        proximal_term = 0.0

        for w, w_t in zip(self.parameters(), global_classifier.parameters()):
            proximal_term += (w - w_t).norm(2)

        loss = c_loss_cls+ (mu / 2) * proximal_term
        
        loss.backward(retain_graph=True)
        
        
        
        self.classifier_optimizer.step()
        softmax_output, xa, logits = self.classifier(x)
        batch_score=0
        total_norm =0

        for i in range(num_img):
            #self.classifier_optimizer.zero_grad()
            self.classifier_optimizer.zero_grad()
            
            
            sample_loss = criterion(torch.log(softmax_output[i] +eps), y[i])

            # print(sample_loss)
            # sample_loss = sample_loss+ (mu / 2) * proximal_term
            sample_loss.backward(retain_graph=True) 


            #sample_loss = model_p.classify_criterion(torch.log(softmax_output[i]+eps), y[i])
            
            

            
            for p in self.parameters():
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)

            # batch_score += sample_loss
            batch_score += total_norm
            
            

        
        
        # print(f'batchscore={batch_score}')
        #self.classifier_optimizer.zero_grad()
        
        # for i in range(len(score_lst)):
        #     importance_score[i] = importance_score.get(i,0) + (((iter+1)*(math.log(localepoch)+0.5772)))*score_lst[i]

   
        # print(f'iptscore={importance_score}')             
        

        
        return batch_score
    
    def pretrain_a_batch_classifier(self, x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels):
    
        
        prob_mean = 0.0
        c_loss_flow = 0.0
        kd_loss_flow = 0.0
        flow_xa_prob_mean = 0.0
        # print(len(x))
        # print(len(x[0]))
        # print(len(x[0][0]))
        # print(len(x[0][0][0]))
        softmax_output, xa, logits = self.classifier(x)
        _, predicted = torch.max(softmax_output, 1)
        
        c_loss_cls = self.classify_criterion(torch.log(softmax_output+eps), y)

        
        kd_loss_feature, kd_loss_output, kd_loss  = 0,0,0

        c_loss = c_loss_cls + kd_loss
        #penalty to asy noise
        penalty = conf_penalty(softmax_output)
        if torch.isnan(penalty):
            c_loss = c_loss
        else:
            c_loss = c_loss + penalty 

        correct = (torch.sum(torch.argmax(softmax_output, dim=1) == y)).item()

        self.classifier_optimizer.zero_grad()
        c_loss.backward()
        
        # torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), max_norm=1, norm_type='inf')
        #torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5)
        self.classifier_optimizer.step()

        prob_mean = myitem(prob_mean)
        c_loss_flow = myitem(c_loss_flow)
        kd_loss = myitem(kd_loss)
        kd_loss_flow = myitem(kd_loss_flow)
        kd_loss_feature = myitem(kd_loss_feature)
        kd_loss_output = myitem(kd_loss_output)

        return {'c_loss': c_loss.item(), 'kd_loss': kd_loss, 'correct': correct, 'flow_prob_mean': flow_xa_prob_mean,
                 'c_loss_flow': c_loss_flow, 'kd_loss_flow': kd_loss_flow, 'kd_loss_feature': kd_loss_feature, 'kd_loss_output': kd_loss_output}
    


    def knowledge_distillation_on_output(self, xa, softmax_output, last_classifier, global_classifier):
        if self.k_kd_last_cls>0 and type(last_classifier)!=type(None):
            softmax_output_last, _ = last_classifier.forward_from_xa(xa)
            softmax_output_last = softmax_output_last.detach()
            kd_loss_output_last = self.k_kd_last_cls*MultiClassCrossEntropy(softmax_output, softmax_output_last, T=2)
        else:
            kd_loss_output_last = 0

        if self.k_kd_global_cls>0:
            softmax_output_global, _ = global_classifier.forward_from_xa(xa)
            softmax_output_global = softmax_output_global.detach()
            kd_loss_output_global = self.k_kd_global_cls*MultiClassCrossEntropy(softmax_output, softmax_output_global, T=2)
        else:
            kd_loss_output_global = 0

        return kd_loss_output_last, kd_loss_output_global
    
    def knowledge_distillation_on_xa_output(self, x, xa, softmax_output, last_classifier, global_classifier):
        if self.k_kd_last_cls>0 and type(last_classifier)!=type(None):
            softmax_output_last, xa_last, _ = last_classifier(x)
            xa_last = xa_last.detach()
            softmax_output_last = softmax_output_last.detach()
            kd_loss_feature_last = self.k_kd_last_cls*torch.pow(xa_last-xa, 2).mean()
            kd_loss_output_last = self.k_kd_last_cls*MultiClassCrossEntropy(softmax_output, softmax_output_last, T=2)
        else:
            kd_loss_feature_last = 0
            kd_loss_output_last = 0
        
        if self.k_kd_global_cls>0:
            softmax_output_global, xa_global, _ = global_classifier(x)
            xa_global = xa_global.detach()
            softmax_output_global = softmax_output_global.detach()
            kd_loss_feature_global = self.k_kd_global_cls*torch.pow(xa_global-xa, 2).mean()
            kd_loss_output_global = self.k_kd_global_cls*MultiClassCrossEntropy(softmax_output, softmax_output_global, T=2)
        else:
            kd_loss_feature_global = 0
            kd_loss_output_global = 0
        
        return kd_loss_feature_last, kd_loss_output_last, kd_loss_feature_global, kd_loss_output_global



    def train_a_batch_PREclassifierwithguess(self, x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels,prototypes):
            
            
            #model_p = copy.deepcopy(self)
            model_p = self
            eta=0.01
            mu=0.5
            softmax_output, xa, logits = self.classifier(x)
            num_img = x.size(0)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            criterion = nn.CrossEntropyLoss().to(device)
            
            # feature = self.classifier.features(x)
            # c_loss_cls = self.classify_criterion(torch.log(softmax_output+eps), y)
            c_loss_cls = criterion(logits, y)
            # loss_proto = compute_prototype_alignment_loss(feature, y, prototypes)
            
            loss = c_loss_cls
            # loss = c_loss_cls + 0.05 * loss_proto
            
            importance_score = {}

            
            proximal_term = 0.0

            # for w, w_t in zip(self.parameters(), global_classifier.parameters()):
            #     proximal_term += (w - w_t).norm(2)

            # loss = c_loss_cls+ (mu / 2) * proximal_term
            
            
            loss.backward(retain_graph=True)
            
            
            
            self.pre_optimizer.step()
            softmax_output, xa, logits = self.classifier(x)
            batch_score=0
            total_norm =0
            losses=[]
            n_noise=0
            # print(softmax_output[:, [9,19,10,24]])
            for i in range(num_img):
                #self.classifier_optimizer.zero_grad()
                self.classifier_optimizer.zero_grad()
                
                
                sample_loss = criterion(torch.log(softmax_output[i] +eps), y[i])

                # print(sample_loss)
                # sample_loss = sample_loss+ (mu / 2) * proximal_term


                # sample_loss.backward(retain_graph=True) 1


                #sample_loss = model_p.classify_criterion(torch.log(softmax_output[i]+eps), y[i])
                
                

                
                # for p in self.parameters():
                #     param_norm = p.grad.data.norm(2)
                #     total_norm += param_norm.item() ** 2
                # total_norm = total_norm ** (1. / 2)

                # batch_score += sample_loss
                # batch_score += total_norm 1
                
                losses.append(sample_loss)
                
            combined_losses = torch.stack(losses).detach()
            loss_values = [loss.item() for loss in losses]  
            
            # print('batchloss',loss_values)
            total_loss = torch.stack(losses).sum()
            y1 = y.detach().cpu().numpy()
            
            losses_np = np.array([tensor.cpu().detach().numpy() for tensor in losses]).reshape(-1, 1)

            
            gmm = GaussianMixture(n_components=2, random_state=0)
            gmm.fit(losses_np)  

            
            cluster_labels = gmm.predict(losses_np)

            
            noise_cluster = np.argmax(gmm.means_)  
            clean_cluster = 1 - noise_cluster

            
            n_noise = np.sum(cluster_labels == noise_cluster)
            n_clean = np.sum(cluster_labels == clean_cluster)

            
            noise_ratio = n_noise / 64
            

           
           
            threshold = torch.quantile(combined_losses, (1-noise_ratio)**(0.5))

            
            high_loss_indices = torch.nonzero(combined_losses >= threshold).squeeze()

            # threshold = torch.quantile(combined_losses, 0.05)
            # print("highlossindices,threshold:",high_loss_indices,threshold)
            
            # high_loss_indices = torch.nonzero(combined_losses <= threshold).squeeze()

            high_loss_indices = high_loss_indices.int() 
            
            # print(losses)
            
            # print(f'batchscore={batch_score}')
            #self.classifier_optimizer.zero_grad()
            
            # for i in range(len(score_lst)):
            #     importance_score[i] = importance_score.get(i,0) + (((iter+1)*(math.log(localepoch)+0.5772)))*score_lst[i]
            
            # self.classifier.fc = torch.nn.Identity()  


            # prototypes = self.extract_class_prototypes(
            #     self,
            #     x,y,
                
            # )

            # num_classes = 26
            # print(self.classifier._modules.keys()) 
            # # print(f'iptscore={importance_score}')             
            # self.classifier.eval()
            

            # features_dict = {i: [] for i in range(num_classes)}
            

            # features = {}
            # def get_features(name):
            #     def hook(model, input, output):
            #         features[name] = output.detach()
            #     return hook
            # self.classifier._modules.get('fc2').register_forward_hook(get_features('feat'))
            

            # with torch.no_grad():
                
                    
            #         softmax_output, xa, logits = self.classifier(x)
            #         batch_feats = features['feat'].cpu()
            #         print(len(batch_feats[0]))
            #         # print(batch_feats)
            #         for i in range(len(y)):
            #             cls_idx = y[i].item()
            #             features_dict[cls_idx].append(batch_feats[i])
                    
            #         print(len(features_dict[0]))
            #         print(len(features_dict[9]))


            # # print(features_dict)
            return high_loss_indices.tolist(),total_loss,n_noise
    
    def train_a_batch_classifier(self, x, y, flow, last_classifier, global_classifier, classes_past_task, available_labels,prototypes):
            
            
            #model_p = copy.deepcopy(self)
            model_p = self
            eta=0.01
            mu=0.5
            softmax_output, xa, logits = self.classifier(x)
            num_img = x.size(0)
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            criterion = nn.CrossEntropyLoss().to(device)
            
            # feature = self.classifier.features(x)
            # c_loss_cls = self.classify_criterion(torch.log(softmax_output+eps), y)
            c_loss_cls = criterion(logits, y)
            # loss_proto = compute_prototype_alignment_loss(feature, y, prototypes)

            
            # for w, w_t in zip(self.parameters(), global_classifier.parameters()):
            #     proximal_term += (w - w_t).norm(2)

            # loss = c_loss_cls+ (mu / 2) * proximal_term

            
            loss = c_loss_cls
            # loss = c_loss_cls + 0.05 * loss_proto
            
            importance_score = {}
            
            
            proximal_term = 0.0

            # for w, w_t in zip(self.parameters(), global_classifier.parameters()):
            #     proximal_term += (w - w_t).norm(2)

            # loss = c_loss_cls+ (mu / 2) * proximal_term
            
            self.classifier_optimizer.zero_grad()
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), max_norm=1, norm_type='inf')
            #torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5)
            self.classifier_optimizer.step()

            return {"c_loss": loss.item()}
            
            
            
           
          
            
def ema_update(ema_weights, model, decay=0.999):

    with torch.no_grad():
        for name, param in model.state_dict().items():
            if name not in ema_weights:
                ema_weights[name] = param.detach().clone()
            else:
                ema_weights[name].mul_(decay).add_(param.detach(), alpha=1 - decay)
    return ema_weights
  
def compute_prototype_alignment_loss(features, labels, global_prototypes):
    """
    features: Tensor (B, d)
    labels:   Tensor (B,)
    global_prototypes: Tensor (num_classes, d)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = F.normalize(features, dim=1)
    global_prototypes = F.normalize(global_prototypes.to(device), dim=1)  

    selected_proto = global_prototypes[labels]
    # print('s',selected_proto)

    cosine_sim = F.cosine_similarity(features, selected_proto, dim=1) 
    loss = 1 - cosine_sim.mean()
    return loss