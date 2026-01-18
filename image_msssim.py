import json
import matplotlib.pyplot as plt
import os

def plot_bpp_psnr_from_json(json_path, json_path_1, save_dir):
    # 读取JSON文件
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    with open(json_path_1, 'r') as f:
        data_1 = json.load(f)
    
    # 提取数据
    bpp = data['results']['bpp']
    msssim = data['results']['msssim']

    bpp_1 = data_1['results']['bpp']
    msssim_1 = data_1['results']['msssim']
    
    # 创建图像
    plt.figure(figsize=(10, 6))
    plt.plot(bpp, msssim, 'o-', color='b', linewidth=2, markersize=8)
    plt.plot(bpp_1, msssim_1, 'o-', color='r', linewidth=2, markersize=8)
    
    '''
    # 标注数据点
    for i, (x, y) in enumerate(zip(bpp, psnr)):
        plt.text(x, y, f'QP{i+1}', 
                fontsize=8, 
                ha='right' if i%2 else 'left', 
                va='bottom',
                rotation=45 if i%4 == 0 else 0)
    '''

    # 设置坐标轴
    plt.xlabel('BPP (bits per pixel)', fontsize=12)
    plt.ylabel('MS-SSIM', fontsize=12)
    plt.title('BPP-MSSSIM Curve - homogan Dataset', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 自动调整坐标范围
    plt.xlim(min(bpp_1)*0.9, max(bpp)*1.1)
    plt.ylim(min(msssim)*0.98, max(msssim_1)*1.02)
    
    # 保存图像
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'bpp_msssim_homogan.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f'Successfully saved plot to: {save_path}')

if __name__ == "__main__":
    # 使用示例
    json_file = "/media/alter/WD_BLACK/研究生/工作一/实验数据/光流前逆_0000151/homogan.json"  # JSON文件路径
    output_dir = "/media/alter/WD_BLACK/研究生/工作一/实验数据/光流前逆_0000151/"        # 输出目录

    json_file_1 = "/media/alter/WD_BLACK/研究生/工作一/实验数据/RDVC_00000151/homogan.json"
    
    plot_bpp_psnr_from_json(json_file, json_file_1, output_dir)