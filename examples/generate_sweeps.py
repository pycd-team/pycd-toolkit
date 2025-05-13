# generate_sweeps.py
import os
import json
import argparse

def str2bool(s):
    return s.lower() == "true"

# 生成启动sweep的脚本
def main(params):
    src_dir = params["src_dir"]
    project_name = params["project_name"]
    dataset_names = params["dataset_names"]
    model_names = params["model_names"]
    folds = params["folds"]
    all_dir = params["all_dir"]
    launch_file = params["launch_file"]
    
    # 确保输出目录存在
    if not os.path.exists(all_dir):
        os.makedirs(all_dir)
    
    # 加载wandb配置
    WANDB_API_KEY = os.getenv("WANDB_API_KEY")
    if WANDB_API_KEY is None:
        try:
            with open("../configs/wandb.json") as fin:
                wandb_config = json.load(fin)
                WANDB_API_KEY = wandb_config["api_key"]
        except Exception as e:
            print(f"Error loading wandb config: {e}")
            WANDB_API_KEY = "YOUR_API_KEY"
    
    print(f"Using WANDB_API_KEY: {WANDB_API_KEY}")
    
    with open(launch_file, "w") as fallsh:
        pre = f"WANDB_API_KEY={WANDB_API_KEY} wandb sweep "
        
        # 遍历所有数据集
        for dataset_name in dataset_names.split(","):
            # 遍历所有模型
            for model in model_names.split(","):
                # 构建源yaml文件路径
                fpath = os.path.join(src_dir, f"{model}.yaml")
                
                # 检查源文件是否存在
                if not os.path.exists(fpath):
                    print(f"Warning: Source file {fpath} does not exist. Skipping.")
                    continue
                
                # 读取原始yaml内容
                with open(fpath, "r") as fin:
                    yaml_content = fin.read()
                
                # 遍历所有fold
                for fold in folds.split(","):
                    # 创建目标yaml文件名
                    fname = f"{dataset_name}_{model}_{fold}.yaml"
                    ftarget = os.path.join(all_dir, fname)
                    
                    # 替换必要的参数
                    # 注意：这些替换需要根据你的yaml文件结构进行调整
                    mod_content = yaml_content
                    mod_content = mod_content.replace("assist2009", dataset_name)
                    mod_content = mod_content.replace("[0, 1, 2, 3, 4]", f"[{fold}]")
                    
                    # 添加sweep名称到yaml内容前
                    with open(ftarget, "w") as fout:
                        fout.write(f"name: {dataset_name}_{model}_{fold}\n")
                        fout.write(mod_content)
                    
                    print(f"Created sweep config: {ftarget}")
                    
                    # 添加sweep命令到启动脚本
                    fallsh.write(f"{pre} {ftarget} -p {project_name}\n")
        
        # 添加执行权限
        os.chmod(launch_file, 0o755)
        print(f"Generated sweep launch script: {launch_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", type=str, default="./seedwandb/")
    parser.add_argument("--project_name", type=str, default="pycd-experiments")
    parser.add_argument("--dataset_names", type=str, default="assist2009")
    parser.add_argument("--model_names", type=str, default="neuralcdm")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--all_dir", type=str, default="all_sweeps")
    parser.add_argument("--launch_file", type=str, default="all_start.sh")
    
    args = parser.parse_args()
    params = vars(args)
    print(params)
    main(params)