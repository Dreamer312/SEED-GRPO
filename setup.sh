#conda create -p /data/chenminghan/drg python=3.10 conda activate /data/chenminghan/drg
#pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 -i https://pypi.tuna.tsinghua.edu.cn/simple #--index-url https://download.pytorch.org/whl/cu121
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121


# pip install -r drg_pip.txt
# pip install flash-attn --no-build-isolation

#pip freeze | grep "^nvidia-" | cut -d= -f1 | xargs pip uninstall -y