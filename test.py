import torch

if __name__ == '__main__':
    # try:
    #     torch.cuda.init()
    #     print(f"CUDA initialized successfully")
    # except Exception as e:
    #     print(f"CUDA initialization failed: {e}")
    # print(torch.cuda.is_available())
    # print(torch.cuda.device_count())
    

    ckpt = torch.load('experiments/fine_tuning/fine_tuning.pth', map_location='cpu')
    print(type(ckpt), ckpt.keys())