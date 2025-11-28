import safetensors
import safetensors.torch
import re

def convert_all_model_keys(input_path, output_path):
    tensors = safetensors.torch.load_file(input_path)
    print(tensors.keys())
    new_tensors = {}
    
    for key, value in tensors.items():
        # 使用正则表达式移除开头的'model.'
        new_key = re.sub(r'^model\.', '', key)
        if new_key != key:
            print(f"转换键: {key} -> {new_key}")
        new_tensors[new_key] = value
    
    safetensors.torch.save_file(new_tensors, output_path)
    print(f"所有键转换完成！已保存到: {output_path}")

input_file = "/cpfs/user/renkerui/pretrained/da3/DA3NESTED-GIANT-LARGE/model.safetensors"
output_file = "/cpfs/user/renkerui/pretrained/da3/DA3NESTED-GIANT-LARGE/model.safetensors"
convert_all_model_keys(input_file, output_file)