import os
import time

print("监控训练进度...")
print("="*50)

last_epoch = 0
while True:
    files = os.listdir('models_steady')
    ckpt_files = [f for f in files if f.startswith('ckpt_epoch')]

    if ckpt_files:
        epochs = [int(f.replace('ckpt_epoch', '').replace('.pt', '')) for f in ckpt_files]
        latest = max(epochs)
        if latest > last_epoch:
            print(f"[{time.strftime('%H:%M:%S')}] 最新保存: Epoch {latest}")
            last_epoch = latest

    time.sleep(30)