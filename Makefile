.PHONY: install test demo train clean help gpu-check gui

# Default target
help:
	@echo "Text-to-Animation Model - Poetry GPU Commands"
	@echo "=============================================="
	@echo ""
	@echo "Setup commands:"
	@echo "  make install     - Install dependencies with Poetry (GPU version)"
	@echo "  make install-cpu - Install CPU-only version"
	@echo "  make setup       - Complete GPU setup (install + sample data + test)"
	@echo "  make gpu-check   - Check GPU/CUDA availability"
	@echo ""
	@echo "Usage commands:"
	@echo "  make demo        - Run a quick demo"
	@echo "  make gui         - Launch GUI application"
	@echo "  make test        - Run tests"
	@echo "  make generate    - Generate animation (set PROMPT variable)"
	@echo "  make train       - Train model with sample data"
	@echo "  make notebook    - Start Jupyter notebook"
	@echo ""
	@echo "Development commands:"
	@echo "  make shell       - Activate Poetry shell"
	@echo "  make clean       - Clean generated files"
	@echo "  make format      - Format code with black"
	@echo ""
	@echo "Examples:"
	@echo "  make generate PROMPT='A cat walking'"
	@echo "  make train EPOCHS=10"

gpu-check:
	@echo "Checking GPU/CUDA availability..."
	@nvidia-smi || echo "No CUDA detected"
	@poetry run python -c "import torch; print(f'PyTorch CUDA: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}'); print(f'CUDA Version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" || echo "PyTorch not installed yet"

install:
	@echo "Installing dependencies with GPU support..."
	poetry install

install-cpu:
	@echo "Installing CPU-only dependencies..."
	poetry add torch torchvision torchaudio --index https://download.pytorch.org/whl/cpu
	poetry install

setup: install
	@echo "Creating sample data..."
	poetry run python -c "from utils.video_utils import create_dataset_sample; create_dataset_sample()"
	@echo "Running tests..."
	poetry run python test_model.py
	@echo "Checking GPU setup..."
	make gpu-check
	@echo "Setup complete!"

shell:
	@echo "Activating Poetry shell..."
	poetry shell

test:
	@echo "Running tests..."
	poetry run python test_model.py

demo:
	@echo "Running demo..."
	poetry run python examples/generate_animation.py \
		--prompt "A simple test animation" \
		--output demo_output.gif \
		--num_frames 8 \
		--height 32 \
		--width 32

gui:
	@echo "Launching Animation GUI..."
	@echo "Make sure you have a display (X11/Wayland) available"
	poetry run python run_gui.py

generate:
	@echo "Generating animation with GPU acceleration..."
	poetry run python examples/generate_animation.py \
		--prompt "${PROMPT}" \
		--output "generated_$(shell date +%Y%m%d_%H%M%S).gif" \
		--num_frames ${FRAMES:-16} \
		--height ${HEIGHT:-64} \
		--width ${WIDTH:-64} \
		--device cuda

train:
	@echo "Training model with GPU..."
	poetry run python examples/train_model.py \
		--create_sample \
		--epochs ${EPOCHS:-10} \
		--batch_size ${BATCH_SIZE:-4} \
		--device cuda

train-cpu:
	@echo "Training model with CPU..."
	poetry run python examples/train_model.py \
		--create_sample \
		--epochs ${EPOCHS:-5} \
		--batch_size ${BATCH_SIZE:-1} \
		--device cpu

notebook:
	@echo "Starting Jupyter notebook..."
	poetry run jupyter notebook examples/text_to_animation_demo.ipynb

format:
	@echo "Formatting code with black..."
	poetry run black .

clean:
	@echo "Cleaning generated files..."
	rm -f *.gif *.mp4
	rm -rf sample_data/
	rm -rf test_data/
	rm -rf __pycache__/
	rm -rf */__pycache__/
	rm -rf */*/__pycache__/
	rm -rf checkpoints/
	rm -rf demo_checkpoints/
	rm -rf test_checkpoints/

# Quick development workflow
dev-gpu: install test demo gpu-check
	@echo "GPU development setup complete!"

# CPU fallback workflow
dev-cpu: install-cpu test
	@echo "CPU development setup complete!"

# Check PyTorch installation
pytorch-info:
	@echo "PyTorch installation info:"
	poetry run python -c "import torch; print(f'Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'Device Count: {torch.cuda.device_count()}'); print(f'Current Device: {torch.cuda.current_device() if torch.cuda.is_available() else \"CPU\"}')"