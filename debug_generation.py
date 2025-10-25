#!/usr/bin/env python3
"""
Debug script to trace tensor shapes during generation
"""

import torch
import sys
from pathlib import Path

# Add project to path
sys.path.append(str(Path(__file__).parent))

from models.text_to_animation import create_model

def debug_generation():
    """Debug the specific prompt that's causing issues"""
    
    print("🐛 Debugging Text-to-Animation Generation")
    print("=" * 50)
    
    # Use the exact same parameters as the GUI error
    prompt = "can you give me a black and white animation of c's turning into ss"
    num_frames = 16
    guidance_scale = 7.5
    
    print(f"Prompt: '{prompt}'")
    print(f"Frames: {num_frames}")
    print(f"Guidance: {guidance_scale}")
    print()
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {device}")
        
        # Create model
        print("Creating model...")
        model = create_model(num_frames=num_frames, height=64, width=64)
        model = model.to(device)
        print(f"✅ Model created: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
        print()
        
        # Debug text encoding
        print("🔍 Step 1: Text Encoding")
        print("-" * 30)
        
        # Test text encoding separately
        text_embeddings = model.encode_text(prompt)
        print(f"Text embeddings shape: {text_embeddings.shape}")
        
        # Test unconditional encoding
        uncond_embeddings = model.encode_text([""])
        print(f"Uncond embeddings shape: {uncond_embeddings.shape}")
        
        # Test concatenation
        if text_embeddings.shape != uncond_embeddings.shape:
            print(f"⚠️  Shape mismatch detected!")
            print(f"Text: {text_embeddings.shape}")
            print(f"Uncond: {uncond_embeddings.shape}")
            
            # Apply the fix logic
            batch_size = 1
            if text_embeddings.shape[0] != uncond_embeddings.shape[0]:
                if text_embeddings.shape[0] == 1:
                    text_embeddings = text_embeddings.repeat(batch_size, 1, 1)
                    print(f"Repeated text embeddings: {text_embeddings.shape}")
                if uncond_embeddings.shape[0] == 1:
                    uncond_embeddings = uncond_embeddings.repeat(batch_size, 1, 1)
                    print(f"Repeated uncond embeddings: {uncond_embeddings.shape}")
        
        combined_embeddings = torch.cat([uncond_embeddings, text_embeddings], dim=0)
        print(f"Combined embeddings shape: {combined_embeddings.shape}")
        print()
        
        # Debug latent initialization
        print("🔍 Step 2: Latent Initialization")
        print("-" * 30)
        
        batch_size = 1
        latents = torch.randn(
            (batch_size, 4, num_frames, model.height // 8, model.width // 8),
            device=device
        )
        print(f"Initial latents shape: {latents.shape}")
        
        # Debug classifier-free guidance expansion
        latent_model_input = torch.cat([latents] * 2)
        print(f"Expanded latents shape: {latent_model_input.shape}")
        print()
        
        # Debug VideoUNet forward pass step by step
        print("🔍 Step 3: VideoUNet Forward Pass")
        print("-" * 30)
        
        # Get first timestep
        model.scheduler.set_timesteps(model.num_inference_steps, device=device)
        t = model.scheduler.timesteps[0]
        print(f"Timestep: {t}")
        
        # Scale model input
        latent_model_input_scaled = model.scheduler.scale_model_input(latent_model_input, t)
        print(f"Scaled input shape: {latent_model_input_scaled.shape}")
        
        # Debug the VideoUNet forward step by step
        print("\n🔍 VideoUNet Internal Debug:")
        
        # Get the VideoUNet
        video_unet = model.video_unet
        
        sample = latent_model_input_scaled
        timestep = t
        encoder_hidden_states = combined_embeddings
        
        print(f"Sample input: {sample.shape}")
        print(f"Timestep: {timestep}")
        print(f"Encoder hidden states: {encoder_hidden_states.shape}")
        
        # Step through VideoUNet forward method
        batch_size, channels, frames, height, width = sample.shape
        print(f"Batch: {batch_size}, Channels: {channels}, Frames: {frames}, H: {height}, W: {width}")
        
        # Reshape for 2D processing
        sample_reshaped = sample.permute(0, 2, 1, 3, 4).contiguous()
        sample_flat = sample_reshaped.view(batch_size * frames, channels, height, width)
        print(f"Reshaped sample: {sample_flat.shape}")
        
        # Handle text embeddings for frame expansion
        emb_batch_size = encoder_hidden_states.shape[0]
        seq_len, hidden_dim = encoder_hidden_states.shape[1], encoder_hidden_states.shape[2]
        print(f"Embedding batch: {emb_batch_size}, Seq len: {seq_len}, Hidden dim: {hidden_dim}")
        
        # This is where the error might occur
        encoder_hidden_states_expanded = encoder_hidden_states.unsqueeze(1).repeat(1, frames, 1, 1)
        print(f"Expanded embeddings: {encoder_hidden_states_expanded.shape}")
        
        encoder_hidden_states_final = encoder_hidden_states_expanded.view(emb_batch_size * frames, seq_len, hidden_dim)
        print(f"Final embeddings: {encoder_hidden_states_final.shape}")
        
        # Check if dimensions match for UNet
        print(f"\n🔍 Dimension Check:")
        print(f"Sample for UNet: {sample_flat.shape} (batch*frames, channels, h, w)")
        print(f"Embeddings for UNet: {encoder_hidden_states_final.shape} (batch*frames, seq_len, hidden)")
        print(f"Expected batch match: {sample_flat.shape[0]} == {encoder_hidden_states_final.shape[0]}")
        
        if sample_flat.shape[0] != encoder_hidden_states_final.shape[0]:
            print("❌ BATCH SIZE MISMATCH DETECTED!")
            print(f"Sample batch: {sample_flat.shape[0]}")
            print(f"Embedding batch: {encoder_hidden_states_final.shape[0]}")
            return False
        
        # Handle timestep
        if timestep.dim() == 0:
            timestep_expanded = timestep.expand(batch_size * frames)
        else:
            timestep_expanded = timestep.repeat_interleave(frames)
        print(f"Timestep expanded: {timestep_expanded.shape}")
        
        print("\n🎯 Attempting UNet forward pass...")
        
        # Try the actual UNet call
        output = video_unet.unet_2d(sample_flat, timestep_expanded, encoder_hidden_states_final).sample
        print(f"✅ UNet output: {output.shape}")
        
        print("\n🎉 Debug successful! The issue might be elsewhere.")
        return True
        
    except Exception as e:
        print(f"\n❌ Error at debug step: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_simple_generation():
    """Test with a very simple prompt"""
    print("\n" + "="*50)
    print("🧪 Testing Simple Generation")
    print("="*50)
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = create_model(num_frames=4, height=32, width=32)  # Very small for testing
        model = model.to(device)
        
        # Test with simple prompt
        simple_prompt = "cat"
        print(f"Testing simple prompt: '{simple_prompt}'")
        
        with torch.no_grad():
            animation = model.generate(
                simple_prompt,
                num_frames=4,
                guidance_scale=7.5
            )
        
        print(f"✅ Simple generation successful: {animation.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Simple generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Starting debug session...")
    
    # First test simple generation
    simple_success = test_simple_generation()
    
    if simple_success:
        print("\n" + "="*70)
        print("Simple generation works, debugging the specific prompt...")
        debug_generation()
    else:
        print("\nEven simple generation fails, there's a fundamental issue.")