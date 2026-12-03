# 复现脚本自动化搬运脚本
# 用于将原始数据文件复制到当前目录下，便于复现
import shutil
import os

src_dir = r'd:\商业数据分析\CDA教材资料2025\20260830 CDA教材资料2025\2《CDA 二级认证教材：量化策略分析》\第7章-特征降维方法'
dst_dir = os.path.dirname(__file__)

for fname in ['profile_telecom.csv', 'cities_10.csv']:
    src = os.path.join(src_dir, fname)
    dst = os.path.join(dst_dir, fname)
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
        print(f'已复制 {fname} 到当前目录')
    else:
        print(f'{fname} 已存在，跳过')
print('数据文件准备完毕。')