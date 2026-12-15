'''
Training process for Unet model
'''

__author__ = "Matthew Patrick, Lauren Grae, Rosnel Leyva-Cortes" 


import tqdm
import torch 
import torch.nn.functional as F
import numpy as np
from utility.settings import *
from utility.plotting import *
import datetime
init_training()
#import matplotlib.pyplot as plt

#from skimage import morphology


#from unet_model.losses.Skeaw_Bort_loss import SkeletonAwareWeight, calculate_class_weight, calc_back_skelen_torch, minus_torch, get_tfn, soft_dilate
import topogpu

#--------------------------------------TRAINING STEP------------------------------------------------------------------------


def epoch(model, train_dataloader, val_dataloader, loss_fn, 
          optimizer, device, epoch, num_epochs, saving_rate, 
          redoing_epoch_after_loading_from_pretrained_weights, weights_save_folder_path):
    
    model.train(True) 
    train_losses = []
    #val_losses = []

    tqdm_train_dataloader = tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} - Training") 

    for images,labels, names in tqdm_train_dataloader: 

        #NOTE: The training and validation outputs are not being used so they don't have to be returned 
        # print("images", images.shape)
        # print("labels", labels.shape)
        #loss, outputs = training_step(images, labels, model, loss_fn, optimizer, device)    

        train_loss = training_step(images, labels, model, epoch, loss_fn, optimizer, device) 
        train_losses.append(train_loss.item())


    #saves model params after a certain amount of epochs 
    if epoch % saving_rate == 0: 
        ##TODO: think about whether to save as epoch (python starts from 0)
        # or epoch + 1 (to start from 1, as in the print statements)
        # after the first (zeroth) epoch, the model saves 
        #torch.save(model.state_dict(), f'{MODEL_PARAMS.split(".")[0]}_{epoch}_{datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")}.pth')


        ## I don't need to save the optimizer state dict
        ## unless I want to do learning rate schduling, which I am not yet doing. 
        ## Therefore, I should save the learning rate to make sure I am not 
        ## accidentally changing it (resuming training with a different learning rate 
        # than I started with).
        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'learning_rate': optimizer.param_groups[0]['lr'],
            'epoch': epoch,
            #'train_losses': train_losses
            }



        #torch.save(model.state_dict(),f"{weights_save_folder_path}/epoch_{epoch}.pth")
        torch.save(checkpoint, f"{weights_save_folder_path}/epoch_{epoch}.pth")

        #validation step
        #NOTE: 
        # See the comment in training_datasets.py about why I don't think it is necessary to split the dataset into training and validation.
        # also see the comment in run_training.py about how I am leaving the validation kwargs in the functions for now out of laziness
        # but they are not being used 

    # tqdm_val_dataloader = tqdm.tqdm(val_dataloader, desc=f"Epoch {epoch}/{num_epochs} - Validation")

    # with torch.no_grad():
    #     for images, labels, names in tqdm_val_dataloader:
    #         #val_loss, validation_outputs = validation_step(images, labels, model, loss_fn, device)
    #         val_loss = validation_step(images, labels, model, loss_fn, device)

    #         val_losses.append(val_loss.item())
    
    # Logging the metrics
    train_loss = sum(train_losses) / len(train_losses)
    #val_loss = sum(val_losses) / len(val_losses)

    train_losses.append(train_loss)
    #val_losses.append(val_loss)
   
    #print(f"Epoch {epoch}/{num_epochs}:")
    print(f"Training Loss: {train_loss}")
    #print(f"Validation Loss: {val_loss}")

    

    #return train_loss, val_loss
    return train_loss


def training_step(batch_images, batch_labels, model, current_epoch, loss_fn, optimizer, device='cpu'):
    if device == 'cpu':
        raise ValueError("CPU is not supported for training. \n Please use a GPU for training.")
    model.train(True) 
    optimizer.zero_grad() 
    batch_images = batch_images.to(device)
    batch_labels = batch_labels.to(device)
    outputs = model.forward(batch_images)
    
    
    # for i in range(outputs.shape[0]):
    #     non_binarized_fraction = 


    # print("outputs max:", torch.max(outputs))
    # print("outputs min:", torch.min(outputs))

    # what is the shape of outputs? 
    #num_dangling_endpoints = num_dangling_endpoints(outputs)
    #are_there_dangling_endpoints = are_there_dangling_endpoints(outputs)
    #loss = loss_fn(outputs, batch_labels)

    #NOTE: hardcoded for these 1 channel images, outputs (from dataloader) has shape 
    # (batch_size, 1, image_width, image_height) 
    # or maybe (batch_size, 1, image_height, image_width)
    # I'm not sure which is the height and which is the width since 
    # the images are square so the height and width are the same
    #TODO: check this with Wayne's validation data, for example, 
    # since those images are not square


    #NOTE:The dangling enpoints check doesn't work 
    # unless the image is binary pixel values all 0 and 1 (or 255)
    #because otherwise the boundary is not all completely black
    # 
     
    # binarization_loss_factor = 1 
    # dangling_endpoints_loss_factor=1

    #outputs[outputs !=0] = 1
    #outputs[outputs !=1] = 0

    #loss_factor = 1
   # binarized_outputs = (outputs > 0.5).float().detach().cpu() 
   # print("starting loop ...")
   ## for i in range(outputs.shape[0]):
         
        # if np.shape(np.where(outputs[i,0].detach().cpu()==0.0))[1]+np.shape(np.where(outputs[i,0].detach().cpu()==1.0))[1] < outputs[i,0].flatten().shape[0]:
        #     # loss = 10*loss_fn(outputs,batch_labels)
        #     # break
        #     binary = False 
        #     loss_factor=5
            
        # else: 
        #     binary = True

        # elif np.max(outputs[i,0]) <= 1.0: 
        #     if np.shape(np.where(outputs[i,0]==0.0))[1]+np.shape(np.where(outputs[i,0]==1.0))[1] < outputs[i,0].flatten().shape():
        #         loss = 10*loss_fn(outputs,batch_labels)
        #         break     
        # print("*"*20)
        # print("interation:", i)
        # print("maximum outputs value:" ,torch.max(outputs[i,0]))
        # print("minimum outputs value:", torch.min(outputs[i,0]))

        # print("maximum labels value:", torch.max(batch_labels[i,0]))
        # print("minimum labels value:", torch.min(batch_labels[i,0]))

        # print("individual loss:", loss_fn(outputs[i,0], batch_labels[i,0]))
        # print("batch loss:", loss_fn(outputs, batch_labels))
        # print("*"*20)


        # if binary and ... 
        # print("*"*20)
        # print("iteration:",i)
        # # print("max output:",torch.max(outputs[i,0]))
        # print("min output:",torch.min(outputs[i,0]))
        # print("max binarized output:",torch.max(binarized_outputs[i,0]))
        # print("min binarized output:",torch.min(binarized_outputs[i,0]))
        # print("this iteration loss function:", loss_fn(outputs[i,0], batch_labels[i,0]))
        # print("loss function:", loss_fn(outputs,batch_labels))
        #print("starting dangling endpoint check")
        #if torch.max(outputs[i,0]) > 0.8 and are_there_dangling_endpoints(outputs[i,0].detach().cpu() ):


        # if torch.min(outputs[i,0])<0.9:
        #     threshold = 0.95
        #elif torch.min(outputs[i,0])<0.999
        #   threshold = 0.95
        #else:
        #   threshold=1.0

        ### START HERE ###
        # if threshold == 0.5: 
            # if torch.max(outputs[i,0]) < 0.99 and torch.min(outputs[i,0]) <= 0.5: 
            #   threshold = 0.5
            # elif torch.max(outputs[i,0]) < 0.99 and torch.min(outputs[i,0]) < 0.8: 
            #   threshold = 0.8
            # elif torch.where(outputs[i,0]==0.0))[0].shape[0]+torch.where(outputs[i,0]==1.0))[0].shape[0] == outputs[i,0].flatten().shape[0]:
            #   threshold = 1.0 #although in this case, any threshold >0 is the same, so maybe this is unnecessary? 
            # elif torch.max(outputs[i,0]) > 0.9999 and torch.min(outputs[i,0]) < 0.5:
            #   threshold = 0.99
            # elif torch.max(outputs[i,0]) > 0.999 and torch.min(outputs[i,0]) < 0.6: 

            # for epoch 10, the threshold should be 0.75 
            # ZOOM IN ON THAT AREA AND TEST THIS 
            # ANY WHY IT IS TRUE FOR THRESHOLD = 0.85 BUT FALSE FOR 0.8
        # 


       


      ##  if are_there_dangling_endpoints_test(outputs[i,0]):

        
         #   print("There are dangling endpoints")
      ##      loss = 10*loss_fn(outputs, batch_labels)
       ##     break
           # dangling_endpoints = True
           # loss_factor*=2
      ##  else:
          #  print("There are not dangling endpoints")
       ##     if i == outputs.shape[0]-1:
           #     print("final iteration of batch")
        ##        loss = loss_fn(outputs,batch_labels)
            #dangling_endpoints = False
       # print("*"*20)
        # if binary == False or dangling_endpoints == True:
        #     break

        # else:
        #     loss = loss_fn(outputs, batch_labels)
        
   # num_binarized_pixels = torch.where(outputs == 0.0)[0].shape[0] + torch.where(outputs == 1.0)[0].shape[0] 
   # frac_binarized_pixels = num_binarized_pixels/outputs.flatten().shape[0]
    
    sigmoid_outputs = torch.sigmoid(outputs)
    
    
    # #skeaw part
    # # calculate weight map 
    # weight_func = SkeletonAwareWeight()
    # loss = 0 
    
    # for i in range(len(batch_labels)):
        
    #     label = -1.0*(batch_labels[i] - 1.0)
    #     sigmoid_output = -1.0*(sigmoid_outputs[i] - 1.0)
    
    #     weight_map = weight_func._get_weight(label.squeeze().cpu().numpy())
    
    
    #     class_weight = calculate_class_weight(label)
    
    
    
    
    # # Bort part
    
    #     test_back, label_back_skelen, label_fore_skelen = calc_back_skelen_torch(label.to(device))
    
    
    
    #     pred_back, pred_back_skelen, pred_fore_skelen= calc_back_skelen_torch((sigmoid_output < 0.5).float().to(device))


    #     #TODO: once the below fn, tp, etc. calculations are verified to work, 
    #     # move them to a separate function in Skeaw_Bort_loss.py 
        
    #     #fn = minus_torch(batch_labels[i], sigmoid_outputs[i])  # fn  label = 1 & pred = 0
    #     fp = minus_torch(sigmoid_output, label)  # fp  label = 0 & pred = 1
    #     tn =  F.relu((1-label) - fp)  # tn label = 0 & pred = 0
    #     #tp = F.relu(batch_labels - fn)   # tp label = 1 & pred = 1

    
    #     #tfn = get_tfn(sigmoid_outputs, batch_labels, pred_back_skelen, label_fore_skelen, get_conn=True)
    #     tfp = get_tfn(label, sigmoid_output, label_back_skelen, pred_fore_skelen, get_conn=False)  # Swapping 'pred' and 'label' would change calculating TFN to calculating TFP
    
        
    #     dilate_label = soft_dilate(label.unsqueeze(1)).squeeze(1)  # tolerate some offset
    #     tfp[dilate_label > 0] = 0
        
        
    #     ffp = minus_torch(fp, tfp)  # ffp = fp - tfp
    #     #ffn = minus_torch(fn, tfn)  # ffn = fn - tfn
        
    #     logit = torch.softmax(sigmoid_output.reshape(1,1,outputs.shape[2],outputs.shape[3]), dim=2)
    #     bort_weight_sum = 0.0

    #     fp_prob = tn*(1-logit[:, 0, :, :])+class_weight[:, 1, :].unsqueeze(-1)*tfp*(1-logit[:, 0, :, :]) + ffp*(logit[:, 0, :, :])
    #     bort_weight_sum += (tn.sum() + (class_weight[:, 1, :].unsqueeze(-1)*tfp).sum()+ffp.sum())
        
    
    
        
    #     #loss = 0
    #     weight_maps = torch.tensor(weight_map, device = batch_labels.device).unsqueeze(0).permute(0,3,1,2) # .float()
    #     weight_sum = 0.0
    #     obj_temp = None
    #     w0 = 10
    #     #d_iter = 2
        
        
    #     ## calculate the skeleton-aware loss
    #     ## TODO: maybe move this to a separate function in Skeaw_Bort_loss.py
        
    #     for idx in [1, 0]:
    #         if idx == 0:  # object/background
    #             mask = 1 - label.unsqueeze(0).float()  # B, C, W, H
    #         else:
    #             mask = label.unsqueeze(0).float()

    #         wc = class_weight[:, idx, :].unsqueeze(-1)
    #         this_weight = weight_maps[:, idx, :, :] 
            

    #         weight_map = w0 * this_weight + wc * mask[:, 0, :, :]   # formula(3) & (4) in paper



                
    #         if idx == 1:   # boundary
    #             bck_weight = weight_maps[:, 0, :, :]*w0 + class_weight[:, 0, :].unsqueeze(-1)*(1-mask[:, 0, :, :])
    #             label_dilate = soft_dilate(mask)
    #             # if 'bort' not in method:
    #             #     for _ in range(d_iter-1):
    #             #         label_dilate = soft_dilate(label_dilate)
    #             # else:  # defalut dilate=2
    #             label_dilate = soft_dilate(label_dilate)
    #             # print(' mask ', mask.size())
    #             label_dilate = label_dilate[:, 0, :, :]
    #             #  md in formula(2) in paper
    #             obj_temp = ((1-weight_maps[:, 0, :, :])*w0 + wc*mask[:, 0, :, :]) * label_dilate
    #             obj_temp[obj_temp <= bck_weight] = 0.0
    #             weight_map += (obj_temp * (1-mask[:, 0, :, :]))
                
    #         if idx == 0:   #  md in formula(2) in paper
    #             weight_map[obj_temp > weight_map] = 0.0
                
                
    #         #print("weight map shape:", weight_map.shape)
                
    #         #loss += -1 * weight_map * (torch.log(logit[:, idx, :, :].reshape(weight_map.shape)) + eps)
    #         #print("weight map sum", weight_map.sum())
    #         weight_sum += weight_map.mean()   
                
                
    #         loss_wp = weight_sum.mean()

    #         bort_loss =  (fp_prob).sum() / bort_weight_sum
    #         loss_wp += bort_loss
    
    # num_sigmoid_binarized_pixels = torch.where(sigmoid_outputs <= 0.1)[0].shape[0] + torch.where(sigmoid_outputs == 1.0)[0].shape[0] 
    # frac_sigmoid_binarized_pixels = num_sigmoid_binarized_pixels/sigmoid_outputs.flatten().shape[0]

    # # if frac_binarized_pixels !=0: 
    # #     pass
    
    # if frac_sigmoid_binarized_pixels !=0: 
    #     pass
    
    #sigmoid_outputs_thresholded = (sigmoid_outputs > 0.5).float() 
    
    #straight_through_estimated_outputs = straight_through_estimator(outputs)
    #lambda is coefficient of regularization term
    #loss = loss_fn(outputs,batch_labels) + 5.0*(sigmoid_outputs*(1.0 - sigmoid_outputs)).mean()
    
    #Gaussian_dist = torch.distributions.normal.Normal(0.5,0.15)
    #Gaussian_outputs = torch.exp(Gaussian_dist.log_prob(sigmoid_outputs))
    
    sigmoid_loss = torch.mean(sigmoid_outputs*(1.0 - sigmoid_outputs))
    #intermediate_values_loss = torch.sum((sigmoid_outputs > 0.4) & (sigmoid_outputs < 0.6))
   
   
    loss = loss_fn(outputs,batch_labels) + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss #+ loss_wp
    
#     if current_epoch < 50: 
#         loss = loss_fn(outputs,batch_labels) + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss
#     else:
# #       loss = loss_fn(outputs,batch_labels) + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss + 1e-1*num_dangling_endpoints_test((sigmoid_outputs < 0.5), threshold=0.5)
#        tg = topogpu.create2D_batch(outputs.shape[0], outputs.shape[2], outputs.shape[3], "uchar", deviceID = device.index, verbose = False, debug = False)
#        tg.compute_PH_from_array(sigmoid_outputs.squeeze().detach().cpu().numpy() > 0.5)          # imgs: (B, H, W), C-contiguous, B <= 32
#        tg.get_results()              # list of B arrays, each (N_b, 7)
#        outputs_pairs = tg.get_pairNum(0)
       
#        tg.compute_PH_from_array(batch_labels.squeeze().detach().cpu().numpy()) #batch_labels already binary
#        tg.get_results()
#        labels_pairs = tg.get_pairNum(0)
       
#        loss = loss_fn(outputs,batch_labels) + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss + 1e-1*abs(outputs_pairs - labels_pairs)
        #where_dangling_endpoints = where_dangling_endpoints_test(sigmoid_outputs, threshold=0.5)
        #weighted_outputs = torch.zeros(sigmoid_outputs.shape, device=sigmoid_outputs.device) + sigmoid_outputs[where_dangling_endpoints]
        #loss = loss_fn(outputs,batch_labels)[0] + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss + 1.0*loss_fn(weighted_outputs, batch_labels)[1]
        #loss = loss_fn(outputs,batch_labels) + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss + 1.0*num_dangling_endpoints_test(-1.0*(torch.tensor(morphology.skeletonize(sigmoid_outputs.squeeze().detach().cpu().numpy() < 0.5)).float()-1.0).reshape(sigmoid_outputs.shape), threshold=0.5)
      
    #loss = loss_fn(outputs,batch_labels) + 0.5*sigmoid_outputs.mean() + 1.0*(sigmoid_outputs*(1.0 - sigmoid_outputs)).mean()
    
    #loss = loss_fn(outputs,batch_labels) + 1.5*sigmoid_outputs.mean() + 2.0*sigmoid_loss + 10*intermediate_values_loss
    
      
  #  loss = loss_fn(outputs, batch_labels) + 1e-3*Gaussian_outputs.mean()
  
   # loss = loss_fn(outputs, batch_labels) + 1.0*sigmoid_outputs.mean()  
    
    
    #loss = loss_fn(outputs, batch_labels) + 10*(torch.abs(sigmoid_outputs.mean() - batch_labels.mean()))
    
   # loss = loss_fn(straight_through_estimated_outputs, batch_labels)
    #loss = 100.0*loss_fn(outputs, batch_labels) if frac_sigmoid_binarized_pixels != 1.0 else loss_fn(outputs, batch_labels)
    #loss = loss_fn(outputs, batch_labels) / frac_sigmoid_binarized_pixels if frac_sigmoid_binarized_pixels != 0 else loss_fn(outputs, batch_labels) * outputs.flatten().shape[0] 
    #loss = loss_fn(outputs, batch_labels) #*loss_factor  #+ num_dangling_endpoints #maybe multiply by a constant?
  #  print("ended loop")
    loss.backward()
    optimizer.step() 
    return loss  #, outputs

def validation_step(batch_images, batch_labels, model, loss_fn, device='cpu'):
    if device == 'cpu':
        raise ValueError("CPU is not supported for training. \n Please use a GPU for training.")

    model.train(False)  # Set the model to evaluation mode
    with torch.no_grad():
        model.train(False) 
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)
        outputs = model.forward(batch_images)
        
        #NOTE: see note in training_step

        #outputs[outputs !=0] = 1 
        #outputs[outputs != 1] = 0

        # binarization_loss_factor = 1 
        # dangling_endpoints_loss_factor=1

        #loss_factor = 1

        #outputs = (outputs > 0.5).float()

        #binarized_outputs = (outputs > 0.5).float().detach().cpu() 

        # for i in range(outputs.shape[0]):
        #     # if np.shape(np.where(outputs[i,0].detach().cpu()==0.0))[1]+np.shape(np.where(outputs[i,0].detach().cpu()==1.0))[1] < outputs[i,0].flatten().shape[0]:
        #     #     binary = False 
        #     #     loss_factor=5
            
        #     # else: 
        #     #     binary = True

        #     #if torch.max(outputs[i,0]) > 0.8 and are_there_dangling_endpoints(outputs[i,0].detach().cpu()):
        #     if are_there_dangling_endpoints_test(outputs[i,0]):
        #         loss = 10*loss_fn(outputs, batch_labels)
        #         break
        #         # dangling_endpoints = True
        #         # loss_factor*=2
        #     else:
        #         if i == outputs.shape[0]-1:
        #             loss = loss_fn(outputs,batch_labels)
        #         #dangling_endpoints = False
           
        # #     if binary == False or dangling_endpoints == True:
        # #         break
           
        # # loss = loss_fn(outputs, batch_labels)*loss_factor

        # return loss #, outputs

        loss = loss_fn(outputs, batch_labels)
        return loss #, outputs
                

    # #loss = loss_fn(outputs, batch_labels) + num_dangling_endpoints #maybe multiply by a constant?

# I don't think this function gets used 
#TODO: figure out what the MODEL_PARAMS terms is and how else to generate it 
def save_model(model, num_epochs=-1, epoch=-1):
    torch.save(model.state_dict(),  f'{MODEL_PARAMS.split(".")[0]}_{epoch}.pth')
    torch.save(model.state_dict(),  f'{MODEL_PARAMS.split(".")[0]}_{num_epochs}.pth')


def straight_through_estimator(logits, threshold=0.0):
    # Hard threshold in the forward pass
    hard = (logits > threshold).float()

    # Differentiable approximation in the backward pass
    soft = torch.sigmoid(logits)

    # Forward value = hard
    # Backward gradient = gradient of soft
    return hard.detach() - soft.detach() + soft




def are_there_dangling_endpoints(image):
    """
    Checks if there are any dangling endpoints in the image.
    """
    for (row,col), val in np.ndenumerate(image): 
        if val<=0.5 and row>0 and col>0 and row<len(image)-1 and col<len(image)-1: 

            num_neighbors = sum((image[row+1,col]<=0.5, image[row,col+1]<=0.5,  
                    image[row-1,col]<=0.5, image[row,col-1]<=0.5, 
                    image[row+1,col+1]<=0.5, image[row-1,col-1]<=0.5, 
                    image[row+1,col-1]<=0.5, image[row-1,col+1]<=0.5))

            if num_neighbors == 1:
                return True
          
            elif num_neighbors == 2:
               
                if ((image[row-1,col-1]<=0.5 and image[row-1,col]<=0.5) or
                    (image[row-1,col-1]<=0.5 and image[row,col-1]<=0.5) or 

                    (image[row-1,col+1]<=0.5 and image[row-1,col]<=0.5) or
                    (image[row-1,col+1]<=0.5 and image[row,col+1]<=0.5) or

                    (image[row+1,col-1]<=0.5 and image[row+1,col]<=0.5) or
                    (image[row+1,col-1]==0 and image[row,col-1]<=0.5) or

                    (image[row+1,col+1]<=0.5 and image[row+1,col]<=0.5) or
                    (image[row+1,col+1]<=0.5 and image[row,col+1]<=0.5)):

                        return True
                   
            elif num_neighbors == 3:
               if ((image[row-1,col-1]<=0.5 and image[row-1,col]<=0.5 and image[row,col-1]<=0.5) or
                
                (image[row-1,col+1]<=0.5 and image[row-1,col]<=0.5 and image[row,col+1]<=0.5) or

                (image[row+1,col-1]<=0.5 and image[row+1,col]<=0.5 and image[row,col-1]<=0.5) or

                (image[row+1,col+1]<=0.5 and image[row+1,col]<=0.5 and image[row,col+1]<=0.5)):

                        return True
           
    return False


def num_dangling_endpoints(image):
    """
    Counts the number of dangling endpoints in the image.

    Args:
        image: The image to count the number of dangling endpoints in.

    Returns:
        The number of dangling endpoints in the image.
    """
   
    image_endpoints = [] 
    for (row,col), val in np.ndenumerate(image): 
        if val==0 and row>0 and col>0 and row<len(image)-1 and col<len(image)-1: 

            num_neighbors = sum((image[row+1,col]==0, image[row,col+1]==0,  
                    image[row-1,col]==0, image[row,col-1]==0, 
                    image[row+1,col+1]==0, image[row-1,col-1]==0, 
                    image[row+1,col-1]==0, image[row-1,col+1]==0))

            if num_neighbors == 1:
                image_endpoints.append((row,col))

            elif num_neighbors == 2:
                if ((image[row-1,col-1]==0 and image[row-1,col]==0) or
                (image[row-1,col-1]==0 and image[row,col-1]==0) or 

                (image[row-1,col+1]==0 and image[row-1,col]==0) or
                (image[row-1,col+1]==0 and image[row,col+1]==0) or

                (image[row+1,col-1]==0 and image[row+1,col]==0) or
                (image[row+1,col-1]==0 and image[row,col-1]==0) or

                (image[row+1,col+1]==0 and image[row+1,col]==0) or
                (image[row+1,col+1]==0 and image[row,col+1]==0)):

                        image_endpoints.append((row,col))

            elif num_neighbors == 3:
                if ((image[row-1,col-1]==0 and image[row-1,col]==0 and image[row,col-1]==0) or
                
                (image[row-1,col+1]==0 and image[row-1,col]==0 and image[row,col+1]==0) or

                (image[row+1,col-1]==0 and image[row+1,col]==0 and image[row,col-1]==0) or

                (image[row+1,col+1]==0 and image[row+1,col]==0 and image[row,col+1]==0)):

                        image_endpoints.append((row,col))   
               
    return len(image_endpoints)



# Create this once (outside the function)
_NEIGHBOR_KERNEL = torch.tensor(
    [[1, 1, 1],
     [1, 0, 1],
     [1, 1, 1]],
    dtype=torch.float32
)


_SECOND_NEIGHBOR_KERNEL = torch.tensor(
    [[1, 1, 1, 1, 1],
     [1, 0, 0, 0, 1],
     [1, 0, 0, 0, 1],
     [1, 0, 0, 0, 1],
     [1, 1, 1, 1, 1]],
    dtype=torch.float32
)



# _TWO_HORIZONTAL_PIXELS_KERNEL = torch.tensor(
#     [[1, 1, 1, 1, 1],
#      [1, 1, 1, 1, 1],
#      [1, 0, 0, 1, 1],
#      [1, 1, 1, 1, 1],
#      [1, 1, 1, 1, 1]],
#     dtype=torch.float32
    
# )

# _TWO_VERTICAL_PIXELS_KERNEL = torch.tensor(
#     [[1, 1, 1, 1, 1],
#      [1, 1, 0, 1, 1],
#      [1, 1, 0, 1, 1],
#      [1, 1, 1, 1, 1],
#      [1, 1, 1, 1, 1]],
#     dtype=torch.float32
# )

_KERNEL_CACHE = {}
_SECOND_KERNEL_CACHE = {}

# _TWO_HORIZONTAL_PIXELS_KERNEL_CACHE = {}
# _TWO_VERTICAL_PIXELS_KERNEL_CACHE = {}


#TODO: combine get_neighbor_kernel and get_second_neighbor kernel
def get_neighbor_kernel(device):
    if device not in _KERNEL_CACHE:
        _KERNEL_CACHE[device] = _NEIGHBOR_KERNEL.to(device)
    return _KERNEL_CACHE[device]

def get_second_neighbor_kernel(device):
    if device not in _SECOND_KERNEL_CACHE:
        _SECOND_KERNEL_CACHE[device] = _SECOND_NEIGHBOR_KERNEL.to(device)
    return _SECOND_KERNEL_CACHE[device]

# def get_two_horizontal_pixels_kernel(device):
#     if device not in _TWO_HORIZONTAL_PIXELS_KERNEL_CACHE:
#         _TWO_HORIZONTAL_PIXELS_KERNEL_CACHE[device] = _TWO_HORIZONTAL_PIXELS_KERNEL.to(device)
#     return _TWO_HORIZONTAL_PIXELS_KERNEL_CACHE[device]

# def get_two_vertical_pixels_kernel(device):
#     if device not in _TWO_VERTICAL_PIXELS_KERNEL_CACHE:
#         _TWO_VERTICAL_PIXELS_KERNEL_CACHE[device] = _TWO_VERTICAL_PIXELS_KERNEL.to(device)
#     return _TWO_VERTICAL_PIXELS_KERNEL_CACHE[device]


def where_dangling_endpoints_test(tensor,threshold=0.5):
    """
    Detect dangling endpoints in a binary segmentation.

    Parameters
    ----------
    tensor : (Batch_Size, Num_Channels, Height,Width) torch.Tensor
        Tensor on either CPU or GPU.
        Pixels <= threshold are treated as boundary pixels.

    Returns
    -------
    torch.Tensor
        Indices of the dangling endpoints in the tensor
    """


    mask = tensor <= threshold
    
    Batch_Size, Num_Channels, Height, Width = mask.shape

    # Count 8-connected neighbors and second neighbors for each pixel
    kernel = _NEIGHBOR_KERNEL.to(tensor.device)
    kernel = get_neighbor_kernel(tensor.device)
    kernel = kernel[None, None].expand(Num_Channels, 1, 3, 3)    

    second_neighbor_kernel = _SECOND_NEIGHBOR_KERNEL.to(tensor.device)
    second_neighbor_kernel = get_second_neighbor_kernel(tensor.device)
    second_neighbor_kernel = second_neighbor_kernel[None, None].expand(Num_Channels, 1, 5, 5)
    
    # two_horizontal_pixels_kernel = _TWO_HORIZONTAL_PIXELS_KERNEL.to(tensor.device)
    # two_horizontal_pixels_kernel = get_two_horizontal_pixels_kernel(tensor.device)
    # two_horizontal_pixels_kernel = two_horizontal_pixels_kernel[None,None].expand(Num_Channels,1,5,5)
    
    # two_vertical_pixels_kernel = _TWO_VERTICAL_PIXELS_KERNEL.to(tensor.device)
    # two_vertical_pixels_kernel = get_two_vertical_pixels_kernel(tensor.device)
    # two_vertical_pixels_kernel = two_vertical_pixels_kernel[None,None].expand(Num_Channels,1,5,5)

    # neighbor_count = F.conv2d(
    #     mask.float()[None, None],
    #     kernel[None, None],
    #     padding=1
    # )[0, 0]
    
    neighbor_count = F.conv2d(
        mask.float(),
        kernel,
        padding=1,
        groups=Num_Channels
    ) 

    second_neighbor_count = F.conv2d(
        mask.float(),
        second_neighbor_kernel,
        padding=2,
        groups=Num_Channels
    )
    
    # two_horizontal_pixels_neighbor_count = F.conv2d(
    #     mask.float(),
    #     two_horizontal_pixels_kernel,
    #     padding = 2,
    #     groups = Num_Channels        
    # )
    
    # two_vertical_pixels_neighbor_count = F.conv2d(
    #         mask.float(),
    #         two_vertical_pixels_kernel,
    #         padding = 2,
    #         groups = Num_Channels        
    #     )
    
    # Ignore image border (same as original implementation)
    ## First neighbor only
    # C = mask[:, :, 1:-1, 1:-1]
    # #first neighbors
    # N  = mask[:, :, :-2, 1:-1]
    # NE = mask[:, :, :-2, 2:]
    # E  = mask[:, :, 1:-1, 2:]
    # SE = mask[:, :, 2:, 2:]
    # S = mask[:, :, 2:, 1:-1]
    # SW = mask[:, :, 2:, :-2]
    # W  = mask[:, :, 1:-1, :-2]
    # NW = mask[:, :, :-2, :-2]

    #nc = neighbor_count[:, :, 1:-1, 1:-1] 
    nc = neighbor_count[:, :, 2:-2, 2:-2]
    
    
    
    
    # Ignore image border (same as original implementation)
    C = mask[:, :, 2:-2, 2:-2] #First neigbor only: C = mask[:, :, 1:-1, 1:-1]
    #first neighbors
    N  = mask[:, :, 1:-3, 2:-2] #First neighbor only: N  = mask[:, :, :-2, 1:-1]
    NE = mask[:, :, 1:-3, 3:-1] #First neigbor only: NE = mask[:, :, :-2, 2:]
    E  = mask[:, :, 2:-2, 3:-1] #First neigbor only: E  = mask[:, :, 1:-1, 2:]
    SE = mask[:, :, 3:-1, 3:-1] #First neigbor only: SE = mask[:, :, 2:, 2:]
    S  = mask[:, :, 3:-1, 2:-2] #First neighbor only: S  = mask[:, :, 2:, 1:-1]
    SW = mask[:, :, 3:-1, 1:-3] #First neigbor only: SW = mask[:, :, 2:, :-2]
    W  = mask[:, :, 2:-2, 1:-3] #First neigbor only: W  = mask[:, :, 1:-1, :-2]
    NW = mask[:, :, 1:-3, 1:-3] #First neigbor only: NW = mask[:, :, :-2, :-2]

    nc = neighbor_count[:, :, 2:-2, 2:-2] # possibly nc = neighbor_count[:, :, 2:-2, 2:-2]

    #second neighbors 
    NN   = mask[:, :, :-4, 2:-2]
    NNE  = mask[:, :, :-4, 3:-1]
    NNEE = mask[:, :, :-4, 4:]
    NEE  = mask[:, :, 1:-3, 4:] 
    EE   = mask[:, :, 2:-2, 4:]
    SEE  = mask[:, :, 3:-1, 4:]
    SSEE = mask[:, :, 4:, 4:] 
    SSE  = mask[:, :, 4:, 3:-1]
    SS   = mask[:, :, 4:, 2:-2]
    SSW  = mask[:, :, 4:, 1:-3]
    SSWW = mask[:, :, 4:, :-4]
    SWW  = mask[:, :, 3:-1, :-4]
    WW   = mask[:, :, 2:-2, :-4]
    NWW  = mask[:, :, 1:-3, :-4]
    NNWW = mask[:, :, :-4, :-4]
    NNW  = mask[:, :, :-4, 1:-3]
    
    nc2 = second_neighbor_count[:, :, 2:-2, 2:-2] 


    # # two horizontal pixels 
    # nc2horizontal = two_horizontal_pixels_neighbor_count[:,:,2:-2,2:-2]
    
    # # two vertical pixels 
    # nc2vertical = two_vertical_pixels_neighbor_count[:, :, 2:-2,2:-2]



    # isolated pixels
    isolated = C & (nc == 0)

    #
    # One-neighbor endpoint
    #
    dangling1 = C & (nc == 1)

    #
    # Two-neighbor endpoint patterns
    #
    northwest_tip = (NW & N) | (NW & W)
    northeast_tip = (NE & N) | (NE & E)
    southwest_tip = (SW & S) | (SW & W)
    southeast_tip = (SE & S) | (SE & E)

    cond2 = (
        northwest_tip |
        northeast_tip |
        southwest_tip |
        southeast_tip
    )

    dangling2 = C & (nc == 2) & cond2

    #
    # Three-neighbor endpoint patterns
    #
    northeast_corner = N & NE & E #N & NW & NE
    northwest_corner = N & NW & W  #E & NE & SE
    southeast_corner = S & SE & E #S & SW & SE
    southwest_corner  = S & SW & W #W & NW & SW
    
    north_line = N & NE & NW
    south_line = S & SE & SW
    east_line = E & NE & SE
    west_line = W & NW & SW
    
    
   

    cond3 = (
        northeast_corner |
        northwest_corner |
        southeast_corner |
        southwest_corner |
        north_line |
        south_line |
        east_line |
        west_line
    )

    dangling3 = C & (nc == 3) & cond3 #& (nc2 <= 5)
    
    #
    # Four-neighbor endpoint patterns
    #

    # northAndEast = NW & N & NE & E
    # northAndWest = NW & N & NE & W
    # southAndEast = SW & S & SE & E
    # southAndWest = SW & S & SE & W
    # EastAndNorth = NE & E & SE & N
    # EastAndSouth = SE & E & SW & S
    # WestAndNorth = NW & W & SW & N
    # WestAndSouth = SW & W & NW & S

    # cond4 = (
    #     northAndEast |
    #     northAndWest |
    #     southAndEast |
    #     southAndWest |
    #     EastAndNorth |
    #     EastAndSouth |
    #     WestAndNorth |
    #     WestAndSouth
    # )

    #dangling4 = C & (nc == 4) & cond4)
    
    #first_neighbor_endpoints = torch.where(isolated | dangling1 | dangling2 | dangling3)
    
    
    #
    ## Using the second neighbors to find the four-neighbor endpoint patterns
    # 
    
    # northAndEast = NW & N & NE & E
    # northAndWest = NW & N & NE & W
    # southAndEast = SW & S & SE & E
    # southAndWest = SW & S & SE & W
    # EastAndNorth = NE & E & SE & N
    # EastAndSouth = SE & E & SW & S
    # WestAndNorth = NW & W & SW & N
    # WestAndSouth = SW & W & NW & S

    # cond4 = (
    #     northAndEast |
    #     northAndWest |
    #     southAndEast |
    #     southAndWest |
    #     EastAndNorth |
    #     EastAndSouth |
    #     WestAndNorth |
    #     WestAndSouth
    # )
    
    dangling4 = C & (nc==4) & (nc2 < 4) 

    #return torch.where(isolated | dangling1 | dangling2 | dangling3)
    
    
    first_neighbor_includes_north = N & NE & NW
    first_neighbor_includes_south = S & SE & SW
    first_neighbor_includes_east = E & NE & SE
    first_neighbor_includes_west = W & NW & SW
    
    second_neighbor_includes_north = NNWW | NNW | NN | NNE | NNEE | NWW | NEE
    second_neighbor_includes_south = SSWW | SSW | SS | SSE | SSEE | SWW |SEE
    second_neighbor_includes_east = NNEE | NEE | EE | SEE | SSEE | NNE | SSE
    second_neighbor_includes_west = NNWW | NWW | WW | SWW | SSWW | NNW| SSW  
    
    # second_neighbor_includes_north = (NNWW.to(torch.int32) + NNW.to(torch.int32) + NN.to(torch.int32) + NNE.to(torch.int32) + NNEE.to(torch.int32) + NWW.to(torch.int32) + NEE.to(torch.int32)) > 5
    # second_neighbor_includes_south = (SSWW.to(torch.int32) + SSW.to(torch.int32) + SS.to(torch.int32) + SSE.to(torch.int32) + SSEE.to(torch.int32) + SWW.to(torch.int32) + SEE.to(torch.int32)) > 5 
    # second_neighbor_includes_east = (NNEE.to(torch.int32) + NEE.to(torch.int32) + EE.to(torch.int32) + SEE.to(torch.int32) + SSEE.to(torch.int32) + NNE.to(torch.int32) + SSE.to(torch.int32)) > 5
    # second_neighbor_includes_west = (NNWW.to(torch.int32) + NWW.to(torch.int32) + WW.to(torch.int32) + SWW.to(torch.int32) + SSWW.to(torch.int32) + NNW.to(torch.int32) + SSW.to(torch.int32)) > 5  
    
    includes_north = first_neighbor_includes_north & second_neighbor_includes_north
    includes_south = first_neighbor_includes_south & second_neighbor_includes_south
    includes_east = first_neighbor_includes_east & second_neighbor_includes_east
    includes_west = first_neighbor_includes_west & second_neighbor_includes_west    
    
    northern_neighbors = (includes_north & includes_east & includes_west) & (~includes_south)
    southern_neighbors = (includes_south & includes_east & includes_west) & (~includes_north)
    eastern_neighbors = (includes_east & includes_north & includes_south) & (~includes_west)
    western_neighbors = (includes_west & includes_north & includes_south) & (~includes_east)
    
    
    gap_on_one_side = C & (nc == 4) & (nc2 > 5) & (northern_neighbors | southern_neighbors | eastern_neighbors | western_neighbors)
    
    
    indices =  torch.where(isolated | dangling1 | dangling2 | dangling3 | dangling4 | gap_on_one_side )
    #return torch.where(isolated | dangling1 | dangling2 | dangling3 | dangling4)
    #indices = torch.nonzero(isolated | dangling1 | dangling2 | dangling3 | dangling4, as_tuple=True)
    #indices[:, -2:] += 2
    b, c, y, x = indices
    y += 2
    x += 2
    
    return indices
    # This will return the indices of the dangling endpoints in the tensor.
    
    
    
def are_there_dangling_endpoints_test(tensor,threshold=0.5):
    """
    Detect dangling endpoints in a binary segmentation.

    Parameters
    ----------
    tensor : (B, C, H, W) torch.Tensor
        Tensor on either CPU or GPU.
        Pixels <= threshold are treated as boundary pixels.

    Returns
    -------
    bool
    """
    
     # could copy the code from where_dangling_endpoints_test
        #but unncessary. Just call it instead 
        
        
    dangling_indices = where_dangling_endpoints_test(tensor, threshold)


    return len(dangling_indices[0]) > 0  #returns True if there are dangling endpoints, False otherwise

def num_dangling_endpoints_test(tensor,threshold=0.5):
    """
    Detect dangling endpoints in a binary segmentation.

    Parameters
    ----------
    tensor : (B, C, H, W) torch.Tensor
        Tensor on either CPU or GPU.
        Pixels <= threshold are treated as boundary pixels.

    Returns
    -------
    float
    """

    # could copy the code from where_dangling_endpoints_test
    #but unncessary. Just call it instead 
    
    dangling_indices = where_dangling_endpoints_test(tensor, threshold)
    
    #dangling_indices is a tuple of tensors [0,0, x,y] 
    # where the first two are batch and channel indices,
    # and the last two are the y and x coordinates of the dangling endpoints.
    
    # or maybe dangling_indices[0].shape returns a torch.Size object
    return len(dangling_indices[0]) #returns the number of dangling endpoints directly

    # This will return the indices of the dangling endpoints in the tensor.