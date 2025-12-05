import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import time

from model import get_model

# def generate_pseudo_data_via_inversion(teacher_model: nn.Module, 
#                                        num_samples: int, 
#                                        input_dim: int, 
#                                        device: torch.device,
#                                        forbidden_class: int = None):
#     """
#     Generates pseudo-data via Model Inversion (Optimization Loop).
    
#     Algorithm:
#     1. Start with random noise z.
#     2. Optimize z using gradient descent to minimize classification loss 
#        (making the teacher confident it is a real class).
#     3. Filter out samples that mimic the forbidden class (optional).
#     """
#     print(f"Generating {num_samples} pseudo-samples via Model Inversion...")
    
#     # 1. Start with random noise, but set requires_grad=True so we can optimize it
#     # We perform inversion in batches to avoid memory issues
#     batch_size = 1024
#     num_batches = (num_samples + batch_size - 1) // batch_size
#     all_pseudo_data = []
    
#     teacher_model.eval() # Teacher is fixed
    
#     for _ in range(num_batches):
#         current_batch_size = min(batch_size, num_samples - len(all_pseudo_data))
        
#         # Initialize z (noise)
#         z = torch.randn(current_batch_size, input_dim, device=device, requires_grad=True)
        
#         # We use an optimizer to update z, NOT the model weights
#         optimizer_z = optim.Adam([z], lr=0.1)
        
#         # We assign random target labels (0 or 1) for the inversion
#         # We want the model to generate valid examples of BOTH classes
#         targets = torch.randint(0, 2, (current_batch_size,), device=device).float().view(-1, 1)
        
#         # 2. Optimization Loop (Gradient Descent on Input)
#         for step in range(100): # 100 steps of optimization
#             optimizer_z.zero_grad()
            
#             outputs = teacher_model(z)
            
#             # Loss = Binary Cross Entropy (push z to look like the target class)
#             # We also add a regularization term to keep z within reasonable bounds (e.g., standard scaled distribution)
#             cls_loss = F.binary_cross_entropy_with_logits(outputs, targets)
#             reg_loss = 0.05 * torch.mean(z**2) # L2 regularization to prevent exploding values
            
#             loss = cls_loss + reg_loss
            
#             loss.backward()
#             optimizer_z.step()
            
#         # 3. Filter (The Privacy Check)
#         # If a forbidden_class is set, we remove generated samples that the Teacher 
#         # predicts as that class.
#         with torch.no_grad():
#             final_logits = teacher_model(z)
#             probs = torch.sigmoid(final_logits)
#             preds = (probs > 0.5).float().view(-1)
            
#             if forbidden_class is not None:
#                 # Keep only samples that DO NOT match the forbidden class
#                 mask = (preds != forbidden_class)
#                 valid_z = z[mask]
                
#                 if len(valid_z) < len(z):
#                     # If we filtered some out, we might need to pad/loop more in a real scenario.
#                     # For this checkpoint, we just append what survived.
#                     pass
#                 else:
#                     valid_z = z
#             else:
#                 # If no specific class is forbidden, we keep high-confidence samples
#                 # (Optional: filter out low confidence "confused" samples)
#                 valid_z = z

#         all_pseudo_data.append(valid_z.detach())
        
#     # Concatenate all batches
#     pseudo_data = torch.cat(all_pseudo_data, dim=0)
    
#     # Truncate if we generated slightly too many due to batching
#     pseudo_data = pseudo_data[:num_samples]
    
#     print(f"  -> Generated {len(pseudo_data)} optimized pseudo-samples.")
#     return pseudo_data
#
# def generate_pseudo_data_via_inversion(teacher_model: nn.Module, 
#                                        num_samples: int, 
#                                        input_dim: int, 
#                                        device: torch.device,
#                                        forbidden_class: int = None):
#     """
#     Generates pseudo-data via Model Inversion (Optimization Loop).
#     Implements rejection sampling to ensure exactly num_samples are returned.
#     """
#     print(f"Generating {num_samples} pseudo-samples via Model Inversion...")
    
#     batch_size = 1024
#     all_pseudo_data = []
#     total_collected = 0
    
#     teacher_model.eval() # Teacher is fixed
    
#     # Safety mechanism: don't loop forever if the model can't generate valid data
#     max_iter = (num_samples // batch_size) * 10 
#     iter_count = 0
    
#     # --- CHANGED: Use a while loop to ensure we get enough data ---
#     while total_collected < num_samples and iter_count < max_iter:
#         iter_count += 1
        
#         # We try to generate a full batch every time to maximize GPU efficiency,
#         # even if we only need a few more samples. We will truncate later.
#         current_batch_size = batch_size
        
#         # Initialize z (noise)
#         z = torch.randn(current_batch_size, input_dim, device=device, requires_grad=True)
        
#         # We use an optimizer to update z, NOT the model weights
#         optimizer_z = optim.Adam([z], lr=0.1)
        
#         # Random targets for inversion
#         targets = torch.randint(0, 2, (current_batch_size,), device=device).float().view(-1, 1)
        
#         # 2. Optimization Loop
#         for _ in range(100): 
#             optimizer_z.zero_grad()
#             outputs = teacher_model(z)
#             cls_loss = F.binary_cross_entropy_with_logits(outputs, targets)
#             reg_loss = 0.05 * torch.mean(z**2) 
#             loss = cls_loss + reg_loss
#             loss.backward()
#             optimizer_z.step()
            
#         # 3. Filter (The Privacy Check / Rejection Sampling)
#         with torch.no_grad():
#             final_logits = teacher_model(z)
#             probs = torch.sigmoid(final_logits)
#             preds = (probs > 0.5).float().view(-1)
            
#             if forbidden_class is not None:
#                 # Keep only samples that DO NOT match the forbidden class
#                 mask = (preds != forbidden_class)
#                 valid_z = z[mask]
#             else:
#                 # Keep all samples
#                 valid_z = z

#         # Append valid samples to our collection
#         if len(valid_z) > 0:
#             all_pseudo_data.append(valid_z.detach())
#             total_collected += len(valid_z)
            
#             # Optional: Print progress
#             if iter_count % 5 == 0:
#                  print(f"  Progress: {total_collected}/{num_samples} samples generated...")

#     if total_collected < num_samples:
#         print(f"Warning: Could only generate {total_collected} valid samples after {max_iter} iterations.")

#     # Concatenate all batches
#     if len(all_pseudo_data) > 0:
#         pseudo_data = torch.cat(all_pseudo_data, dim=0)
#         # Truncate to exact requested amount
#         pseudo_data = pseudo_data[:num_samples]
#     else:
#         # Fallback if absolutely nothing was generated (rare)
#         print("Error: No valid pseudo data generated.")
#         pseudo_data = torch.randn(num_samples, input_dim, device=device)
    
#     print(f"  -> Generated {len(pseudo_data)} optimized pseudo-samples.")
#     return pseudo_data
def generate_pseudo_data_via_inversion(teacher_model: nn.Module, 
                                       num_samples: int, 
                                       input_dim: int, 
                                       device: torch.device,
                                       forbidden_class: int = None):
    """
    Generates pseudo-data via Model Inversion (Optimization Loop).
    Includes Rejection Sampling & Confidence Filtering.
    """
    print(f"Generating {num_samples} pseudo-samples via Model Inversion...")
    
    # Batch size for generation
    batch_size = 1024
    all_pseudo_data = []
    total_collected = 0
    
    teacher_model.eval() # Teacher is fixed
    
    # Safety mechanism: prevents infinite loops if generation is too hard
    max_iter = (num_samples // batch_size) * 20 
    iter_count = 0
    
    # --- 1. Loop until we have enough valid samples ---
    while total_collected < num_samples and iter_count < max_iter:
        iter_count += 1
        
        # Always try to generate a full batch to utilize GPU
        current_batch_size = batch_size
        
        # Initialize z (noise)
        z = torch.randn(current_batch_size, input_dim, device=device, requires_grad=True)
        optimizer_z = optim.Adam([z], lr=0.1)
        
        # Random targets (0 or 1)
        targets = torch.randint(0, 2, (current_batch_size,), device=device).float().view(-1, 1)
        
        # --- 2. Optimization Loop ---
        for _ in range(100): 
            optimizer_z.zero_grad()
            outputs = teacher_model(z)
            cls_loss = F.binary_cross_entropy_with_logits(outputs, targets)
            reg_loss = 0.05 * torch.mean(z**2) 
            loss = cls_loss + reg_loss
            loss.backward()
            optimizer_z.step()
            
        # --- 3. Filter (Privacy Check & Confidence Check) ---
        with torch.no_grad():
            final_logits = teacher_model(z)
            probs = torch.sigmoid(final_logits)
            preds = (probs > 0.5).float().view(-1)
            
            if forbidden_class is not None:
                # Scenario A: Explicitly removing a class (e.g. Income > 50k)
                mask = (preds != forbidden_class)
                valid_z = z[mask]
            else:
                # Scenario B: No forbidden class (Attribute Unlearning)
                # --- NEW LOGIC: Filter out "Confused" Samples ---
                
                # Calculate confidence: distance from 0.5
                # 0.5 = Confused (Distance 0.0)
                # 0.9 or 0.1 = Confident (Distance 0.4)
                confidence = torch.abs(probs - 0.5).view(-1)
                
                # Threshold: 0.2 means we keep probs > 0.7 or probs < 0.3
                # Any sample between 0.3 and 0.7 is discarded as "ambiguous"
                conf_threshold = 0.2 
                
                mask = (confidence > conf_threshold)
                valid_z = z[mask]

        # Append valid samples
        if len(valid_z) > 0:
            all_pseudo_data.append(valid_z.detach())
            total_collected += len(valid_z)
            
            if iter_count % 10 == 0:
                 print(f"  Progress: {total_collected}/{num_samples} samples (Iter {iter_count})...")

    # --- 4. Final Cleanup ---
    if total_collected < num_samples:
        print(f"Warning: Only generated {total_collected} valid samples.")
        if len(all_pseudo_data) == 0:
             # Emergency fallback
             return torch.randn(num_samples, input_dim, device=device)

    # Concatenate and Truncate
    pseudo_data = torch.cat(all_pseudo_data, dim=0)
    pseudo_data = pseudo_data[:num_samples]
    
    print(f"  -> Generated {len(pseudo_data)} optimized, high-confidence pseudo-samples.")
    return pseudo_data

def selective_knowledge_distillation(
    teacher_model: nn.Module,
    forget_data_loader: DataLoader,
    input_dim: int,
    epochs: int,
    lr: float,
    device: torch.device,
    alpha: float = 0.5,
    beta: float = 0.5,
    num_pseudo_samples: int = 10000,
    distill_temp: float = 2.0
):
    """
    Performs source-free unlearning using selective knowledge distillation.
    """
    print("Starting selective knowledge distillation (unlearning)...")
    teacher_model.to(device)
    teacher_model.eval()
    
    student_model = get_model(input_dim).to(device)
    # ============================================================
    # ⬇️⬇️⬇️ 在这里添加冻结权重的代码 (Start) ⬇️⬇️⬇️
    # ============================================================
    
    # 1. 【关键步骤】先加载 Teacher 的权重！
    # 如果不加这一行，冻结的就是随机参数，模型彻底没法用。
    student_model.load_state_dict(teacher_model.state_dict())

    # 2. 冻结底层权重 (Freeze Lower Layers)
    # 我们遍历所有参数，只让名字里包含 "output_layer" 的层可以训练
    print("Freezing lower layers, only training 'output_layer'...")
    # for name, param in student_model.named_parameters():
    #     if "output_layer" not in name:
    #         param.requires_grad = False  # 冻结：不计算梯度
    #     else:
    #         param.requires_grad = True   # 保持解冻
    #         print(f"  -> Trainable layer: {name}")
    # 2. 冻结底层权重，但允许 layer2 和 output_layer 训练
    print("Freezing layer1, training 'layer2' and 'output_layer'...")
    for name, param in student_model.named_parameters():
        # 假设你的模型结构是 layer1 -> layer2 -> output_layer
        # 只要名字里包含 layer2 或者 output_layer，就让它动
        if "layer2" in name or "output_layer" in name:
            param.requires_grad = True
            print(f"  -> Trainable layer: {name}")
        else:
            param.requires_grad = False # 只冻结 layer1

    # 3. 修改优化器
    # 注意：filter(lambda p: p.requires_grad, ...) 意思是只把没冻结的参数传给优化器
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, student_model.parameters()), lr=lr)

    # ============================================================
    # ⬆️⬆️⬆️ 代码添加结束 (End) ⬆️⬆️⬆️
    # ============================================================
    #optimizer = optim.Adam(student_model.parameters(), lr=lr)
    
    # Loss functions
    distill_loss_fn = nn.KLDivLoss(reduction='batchmean')
    forget_loss_fn = nn.KLDivLoss(reduction='batchmean')
    
    # --- UPDATED STEP: Generate Pseudo-Data via Inversion ---
    # Note: In this specific project, we are unlearning an attribute (Occupation), 
    # not a class label (Income). So we usually set forbidden_class=None 
    # unless we specifically want to unlearn "High Income" samples.
    pseudo_data = generate_pseudo_data_via_inversion(
        teacher_model, 
        num_pseudo_samples, 
        input_dim, 
        device, 
        forbidden_class=None 
    )
    # --------------------------------------------------------
    
    # Get teacher's soft labels for the pseudo-data
    with torch.no_grad():
        teacher_pseudo_logits = teacher_model(pseudo_data)
        teacher_pseudo_logits_2d = torch.cat([-teacher_pseudo_logits, teacher_pseudo_logits], dim=1)
        teacher_soft_labels = F.softmax(teacher_pseudo_logits_2d / distill_temp, dim=1)

    pseudo_dataset = TensorDataset(pseudo_data, teacher_soft_labels)
    pseudo_loader = DataLoader(pseudo_dataset, batch_size=64, shuffle=True)
    
    start_time = time.time()
    for epoch in range(epochs):
        student_model.train()
        
        # --- Forgetting Phase ---
        for (inputs, _) in forget_data_loader:
            inputs = inputs.to(device)
            optimizer.zero_grad()
            
            student_logits = student_model(inputs)
            student_logits_2d = torch.cat([-student_logits, student_logits], dim=1)
            
            # Target is a uniform distribution (max uncertainty)
            uniform_dist = torch.full_like(student_logits_2d, 0.5)
            
            loss_forget = forget_loss_fn(
                F.log_softmax(student_logits_2d / distill_temp, dim=1),
                uniform_dist
            )
            
            (loss_forget*beta).backward()
            optimizer.step()
        
        # --- Preservation Phase ---
        # Train on INVERTED pseudo-data to retain general knowledge
        for pseudo_inputs, batch_teacher_soft in pseudo_loader:
            # Re-calculate teacher logits per batch (or use pre-calculated if memory allows)
            pseudo_inputs = pseudo_inputs.to(device)
            batch_teacher_soft = batch_teacher_soft.to(device)
                
            optimizer.zero_grad()
            
            student_logits = student_model(pseudo_inputs)
            student_logits_2d = torch.cat([-student_logits, student_logits], dim=1)
            
            loss_preserve = distill_loss_fn(
                F.log_softmax(student_logits_2d / distill_temp, dim=1),
                batch_teacher_soft
            )
            
            (loss_preserve*alpha).backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Unlearning Epoch {epoch+1}/{epochs} | Preservation Loss: {loss_preserve.item():.4f}")

    end_time = time.time()
    print(f"Unlearning complete. Total time: {end_time - start_time:.2f}s")
    
    return student_model