from setuptools import setup, find_packages

setup(
    name="embodied-ai-hand",
    version="1.0.0",
    description="Embodied AI platform for dexterous robotic hand control using GR00T N1.5",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "opencv-python>=4.8.0",
        "mediapipe>=0.10.0",
        "pyserial>=3.5",
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "Pillow>=10.0.0",
        "pandas>=2.0.0",
        "pyarrow>=14.0.0",
        "tqdm>=4.65.0",
    ],
)
