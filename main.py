#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 14:45:17 2026
@author: gezhy
"""

import os
os.chdir("/media/study/code/python/coauth/")

import pandas as pd
import networkx as nx

from lib.link.utils import setup_logging, set_seed, timer, log_memory, make_output_dir
from lib.link.config import ExperimentConfig 
from lib.link.data_loader import MetadataLoader, PaperDataLoader
from lib.link.pipeline import LinkPredictionPipeline, FeatureConfig
from lib.link.evaluator import ExperimentEvaluator
from lib.link.lgbm_model import LightGBMModel
from lib.link.sklearn_models import RandomForestModel

from lib.link import feat_structural 
from lib.link import graph_features
from lib.link import text_similarity

from lib.link.feature_config import FeatureConfig
from lib.link.feature_base import list_features, BaseFeature

from lib.ge_utils.utils import save_json, load_json
from lib.link.experiment_builder import ExperimentBuilder

from lib.plot.line_plotter import LinePlotter

METADATA_PATH = "data/iiot/0414/metadata.json"
meta_loader = MetadataLoader(METADATA_PATH, base_dir=".")

# 论文数据
cfg = ExperimentConfig()
paper_loader = PaperDataLoader(cfg.paper_data_dir)



#================================================
# 1. 查看网络信息
#================================================

from lib.ge_utils.graph_info import extract_network_info
#from lib.ge_utils.graph_utils import describe_graph, quick_graph_summary

graph_info = {}
for ds in meta_loader.datasets:
    ds_data = meta_loader[ds.dataset_id]
    df = ds_data.load_train_edges()
    edges = [(row['node_u'], row['node_v'], row['weight']) for _, row in df.iterrows()]
    
    graph = nx.Graph()
    graph.add_weighted_edges_from(edges)
    graph_info[ds.dataset_id] = extract_network_info(graph)
    #print(ds.dataset_id)
    #ds = meta_loader['train_2010_2024_test_2025']

info_df = pd.DataFrame(graph_info)
info_df.to_csv('net_info.csv')

info_df = pd.read_csv('output/net_info1.csv',index_col=0)
info_df = info_df.T
info_df[['n_nodes','n_edges']]

from lib.plot.dual_axis_viz import DualAxisVisualizer

# 创建可视化器实例
visualizer = DualAxisVisualizer(figsize=(8,4))
# 绘制图表
visualizer.plot(info_df[['n_nodes','n_edges']], xlabel='',
                title='Network size over time',
                legend_loc='upper left',
                y_labels=['Number of nodes','Number of edges'],
                plot_types=['bar','bar']) #, **kwargs)

# 保存图表（如果指定了路径）
visualizer.save('output/net_info.png')


#——————————————————————————————————————————————————
# 2. 特征诊断
#——————————————————————————————————————————————————

from lib.link.diagnose_features import diagnose_features

ds = meta_loader['train_2010_2024_test_2025']

graph1 = nx.Graph()
df = ds.load_train_edges()
edges = [(row['node_u'], row['node_v'], row['weight']) for _, row in df.iterrows()]
graph1.add_weighted_edges_from(edges)

diagnose_features(graph1)


#——————————————————————————————————————————————————
# 3. 构建实验
#——————————————————————————————————————————————————

#from lib.ge_utils.utils import save_json
#from lib.link.experiment_builder import ExperimentBuilder

def show_exp_results(ab_results, feature_configs):
    idx = 0
    print('group no \t features \t AUC')
    for key, group_result in ab_results.items():
        # 每个group_result有7个dataset
        group_mean = []
        for item in group_result:
            group_mean.append(item['mean'])
        
        feat_name = feature_configs[idx].name
        
        df = pd.DataFrame(group_mean)
        print(f'group{idx} \t {feat_name} \t {df['auc'].mean()}')
        idx = idx + 1
    
    return


#from lib.link.experiment_builder import ExperimentBuilder

# 3.1 局部结构特征的对比实验和消融实验

# 给出基础的实验设置
builder_base = (
    ExperimentBuilder("exp_base")
    .set_model("random_forest", n_estimators=300, min_samples_split=5, max_features="sqrt",
               max_depth=10, min_samples_leaf=2)
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(meta_loader)
    .set_threshold(0.08)
)

#——————————————————————————————————————————————
# 特征对比实验 （逐个对比）
#——————————————————————————————————————————————

feature_configs = [
    FeatureConfig("common_neighbors"),
    FeatureConfig("weighted_common_neighbors"),
    FeatureConfig("jaccard_coefficient"),
    FeatureConfig("adamic_adar"),
    FeatureConfig("resource_allocation"),
    FeatureConfig("salton_index"),
    FeatureConfig("sorensen_index"),
    FeatureConfig("hub_promoted"),
    FeatureConfig("hub_depressed"),
    FeatureConfig("lhn_index"),
    FeatureConfig("preferential_attachment"),
    FeatureConfig("node_degree_features", params={
            "selected": ["degree_u", "degree_v", "degree_diff"]}),
    #FeatureConfig("node_degree_features"),
    
    FeatureConfig("katz_similarity"),       # 路径相似度，不需要直接共同邻居
    FeatureConfig("local_path_index"),
    FeatureConfig("svd_similarity"),
    FeatureConfig("pagerank_features", params={"alpha": 0.85, "tol": 1e-4}),     # 节点重要性
    FeatureConfig("clustering_coefficient"),
    FeatureConfig("local_clustering_avg"),
    FeatureConfig("core_number_features"),
    FeatureConfig("neighbor_overlap"),
    
    FeatureConfig(
            "tfidf_cosine_similarity",
            params={"text_fields": ("title", "abstract"), "max_features": 10000},
            enabled=True,   # ← 有论文数据时改为 True
            ),
    #FeatureConfig("shortest_path"),         # 最短路径距离
    #FeatureConfig("weighted_degree_features"),
]


feature_groups = dict(('feature_'+str(i), feature_configs[i:i+1]) 
                      for i in range(len(feature_configs[:12])))

experiments = ExperimentBuilder.compare_features(
    base_builder=builder_base,
    feature_groups=feature_groups
)

ab_results = {}
for key, exp in experiments.items():
    print(f"==========特征组{key}实验开始===============")
    print()
    feats = []
    for feat in exp._feature_configs:
        feats.append(feat.name)
    ab_results[key] = exp.run()
    print(feats)


show_exp_results(ab_results, feature_configs[:12])

#————————————其他特征的单独实验——————————————————————————
start_idx = 12
end_idx = 20
feature_groups = dict(('feature_'+str(i-start_idx), feature_configs[i:i+1]) 
                      for i in range(start_idx,end_idx))

experiments = ExperimentBuilder.compare_features(
    base_builder=builder_base,
    feature_groups=feature_groups
)

ab_results = {}
for key, exp in experiments.items():
    print(f"==========特征组{key}实验开始===============")
    print()
    feats = []
    for feat in exp._feature_configs:
        feats.append(feat.name)
    ab_results[key] = exp.run()
    print(feats)

show_exp_results(ab_results, feature_configs[start_idx:end_idx])

#==========================================
# 特征确认后的实验
#==========================================

#可移除的特征	neighbor_overlap, svd, katz, 以及除CN外的CN-based特征

final_feature_configs = [
    FeatureConfig("common_neighbors"),
    # 快速局部特征（~4维）
    FeatureConfig("preferential_attachment"),                    # 1维
    FeatureConfig("node_degree_features", params={
        "selected": ["degree_u", "degree_v", "degree_diff"]
    }),                                                           # 3维
    
    # 快速全局特征（~10维）
    FeatureConfig("core_number_features"),                       # 5维（core_u, core_v, core_diff, core_min, core_max）
    FeatureConfig("clustering_coefficient"),                     # 6维（节点+邻居统计）
    FeatureConfig("local_clustering_avg"),                       # 3维（平均聚类系数）
    #FeatureConfig("svd_similarity"),
    FeatureConfig("pagerank_features", params={"alpha": 0.85, "tol": 1e-4}),     # 节点重要性
    
    FeatureConfig(
            "tfidf_cosine_similarity",
            params={"text_fields": ("title", "abstract", "keywords"), "max_features": 10000},
            enabled=True,   # ← 有论文数据时改为 True
            ),
]

# 总维度约：1 + 3 + 5 + 6 + 3 = 18维 + 1 (common neighbors)+2



# 给出基础的实验设置
builder_base = (
    ExperimentBuilder("exp_base")
    .set_model("random_forest", n_estimators=300, min_samples_split=5, max_features="sqrt",
               max_depth=10, min_samples_leaf=2)
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(meta_loader)
    .set_threshold(0.08)
)

#——————————————————————————————————————————————
# 特征对比实验 （逐个对比）
#——————————————————————————————————————————————

feature_groups = dict(('feature_'+str(i), final_feature_configs[i:i+1]) 
                      for i in range(len(final_feature_configs)))

experiments = ExperimentBuilder.compare_features(
    base_builder=builder_base,
    feature_groups=feature_groups
)

ab_results = {}
for key, exp in experiments.items():
    print(f"==========特征组{key}实验开始===============")
    feats = []
    for feat in exp._feature_configs:
        feats.append(feat.name)
    ab_results[key] = exp.run()
    print(feats)


show_exp_results(ab_results,final_feature_configs)


#————————————————————————————————————————
# ── 特征消融实验 ───────────
#————————————————————————————————————————

feature_groups = dict(("feature_"+str(i), final_feature_configs[:i+1]) 
                      for i in range(len(final_feature_configs)))

experiments = ExperimentBuilder.compare_features(
    base_builder=builder_base,
    feature_groups=feature_groups
)

ab_results = {}
for key, exp in experiments.items():
    print(f"==========特征组{key}实验开始===============")
    feats = []
    for feat in exp._feature_configs:
        feats.append(feat.name)
    ab_results[key] = exp.run()
    print(feats)
    #ab_results[key].append(",".join(feats))
    #ab_results[key]["features"] = ",".join(feats)

show_exp_results(ab_results,final_feature_configs)


# ————————————————————————————————————————
# 消融实验结果查看
# ————————————————————————————————————————
idx = 0
print('group no \t features \t AUC')
for key, group_result in ab_results.items():
    # 每个group_result有7个dataset
    group_mean = []
    for item in group_result:
        group_mean.append(item['mean'])
    
    feat_name = final_feature_configs[idx].name
    
    df = pd.DataFrame(group_mean)
    print(f'group{idx} \t {feat_name} \t {df['auc'].mean()}')
    idx = idx + 1

show_exp_results(ab_results,final_feature_configs)
save_json(ab_results, "./output/ab_results.json")

#====================================================
# 优化特征选择后的实验：最终6个特征
#====================================================


final_feature_configs = [
    FeatureConfig("common_neighbors"),
    # 快速局部特征（~4维）
    #FeatureConfig("preferential_attachment"),                    # 1维
    FeatureConfig("node_degree_features", params={
        "selected": ["degree_u", "degree_v", "degree_diff"]
    }),                                                           # 3维
    
    # 快速全局特征（~10维）
    FeatureConfig("core_number_features"),                       # 5维（core_u, core_v, core_diff, core_min, core_max）
    FeatureConfig("clustering_coefficient"),                     # 6维（节点+邻居统计）
    FeatureConfig("pagerank_features", params={"alpha": 0.85, "tol": 1e-4}),     # 节点重要性
    
    FeatureConfig(
            "tfidf_cosine_similarity",
            params={"text_fields": ("title", "abstract", "keywords"), "max_features": 10000},
            enabled=True,   # ← 有论文数据时改为 True
            ),
]


builder = (
    ExperimentBuilder("exp_base")
    .set_model("random_forest", n_estimators=300)
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(meta_loader)
    #.set_calibration(True, "recall")
    .set_threshold(0.1)
)

for fc in final_feature_configs:
    builder.add_feature_config(fc)

print(builder.summary())

results2 = builder.run()
df = pd.DataFrame(results2)

def get_results(results):
    r_df = []
    for item in results:
        r_df.append(item['mean'])
    return r_df

df = pd.DataFrame(get_results(results2))
df.to_csv("result_rm_pa_lca.csv")

save_json(results2, "./result_rm_pa_lca.json")


#======================================================
# 模型对比 
#======================================================

# 给出基础的实验设置
builder = (
    ExperimentBuilder("exp_base")
    
    .add_features("weighted_common_neighbors")
    .add_feature("node_degree_features", 
                 selected=["degree_u", "degree_v", "degree_diff"])
    .add_features("core_number_features", "clustering_coefficient")
    .add_features("pagerank_features", alpha=0.85, tol=1e-4)
    .add_features("tfidf_cosine_similarity",
                 text_fields=("title", "abstract"), max_features=10000)
    
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(meta_loader)
    .set_threshold(0.01)
)


exps = ExperimentBuilder.compare_models(builder, {
    "rf":   ("random_forest", {"n_estimators": 300, 
                               #"min_samples_split": 5, 
                               #"max_features":"sqrt",
                               "max_depth": 30, 
                               #"min_samples_leaf": 2
                               }),
    #"lgbm": ("lightgbm",      {"n_estimators": 300, "learning_rate": 0.05}),
    #"lr":   ("logistic_regression", {"C": 0.8,"penalty": 'l2', "max_iter": 120}),
    #"gb":   ("gradient_boosting")
})

models_results = {}
for key, exp in exps.items():
    print(f"==========模型组{key}实验开始===============")
    key = exp._model_name
    models_results[key] = exp.run()



def show_exp_results(exp_results):
    idx = 0
    print('exp \t model \t AUC \t F1 \t recall \t precision')
    for key, group_result in exp_results.items():
        # 每个group_result有7个dataset
        group_mean = []
        for item in group_result:
            group_mean.append(item['mean'])
        
        df = pd.DataFrame(group_mean)
        print(f"exp{idx} \t {key} \t {df['auc'].mean()} \t {df['f1'].mean()} \t {df['recall'].mean()} \t {df['precision'].mean()}")
        idx = idx + 1
    
    return

show_exp_results(models_results)



#======================================================
# 阈值对比 
#======================================================

builder = (
    ExperimentBuilder("exp_base")
    
    .add_features("weighted_common_neighbors")
    .add_feature("node_degree_features", 
                 selected=["degree_u", "degree_v", "degree_diff"])
    .add_features("core_number_features", "clustering_coefficient")
    .add_features("pagerank_features", alpha=0.85, tol=1e-4)
    .add_features("tfidf_cosine_similarity",
                 text_fields=("title", "abstract"), max_features=10000)
    .set_model("random_forest", n_estimators=300, max_depth=10)
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(meta_loader)
    .set_threshold(0.01)
)

# 下面这个循环应该有的问题，就是阈值的遍历应该放到最里边的循环里，这样计算量最少
# 不过结果就是results的数据结构不太对了，不好显示

t_results = {}
threshold = 0.06
for idx in range(10):
    print(f"==============阈值{idx} {threshold}实验开始==============")
    result = []
    for dataset in meta_loader.datasets:
        print(dataset)
        
        pipeline = builder.build_and_fit(dataset)
        pipeline.threshold = threshold
        result.append(pipeline.evaluate(dataset))
    t_results['t_'+str(threshold)] = result
    threshold = threshold + 0.01


show_exp_results(t_results)

final_results = t_results['t_0.01']

save_json(t_results, './output/exp_threshold_15.json')


# 上面输出的结果通过office保存到csv
df = pd.read_csv('output/exp_threshold.csv')

#from lib.plot.line_plotter import LinePlotter

plotter = LinePlotter(figsize=(6, 3), dpi=300)
plotter.plot(df, x_col="threshold", 
             y_cols=['AUC','F1','recall', 'precision'], y_bottom=0,)
plotter.save('exp_threshold',format='png')

f_index = {}
for item in final_results:
    f_index[item['dataset_id']] = item['mean']

f_df = pd.DataFrame(f_index)
f_df.columns = ["t1","t2","t3","t4","t5","t6","t7"]
f_df = f_df.T

f_df.to_csv('final_results.csv')

plotter.plot(f_df, y_cols=["auc","f1","precision","recall", "accuracy"], 
             xlabel="dataset (time series networks)", y_bottom=0)
plotter.save('final_exp', format='png')

# 重新作图，阈值对于recall的提升是以牺牲precision为代价
results = load_json('./output/exp_threshold_15.json')
# 将输出的结果拷贝到office里保存为csv文件
show_exp_results(results)
df = pd.read_csv('output/exp_threshold_15.csv')
plotter = LinePlotter(figsize=(6, 3.5), dpi=300)
plotter.plot(df, x_col="threshold", ylabel='score',
             y_cols=['F1','recall', 'precision', 'accuracy'], y_bottom=0,)
plotter.save('exp_threshold_15',format='png')


def show_exp_results(exp_results):
    idx = 0
    print('exp \t model \t AUC \t F1 \t recall \t precision \t accuracy')
    for key, group_result in exp_results.items():
        # 每个group_result有7个dataset
        group_mean = []
        for item in group_result:
            group_mean.append(item['mean'])
        
        df = pd.DataFrame(group_mean)
        print(f"exp{idx} \t {key} \t {df['auc'].mean()} \t {df['f1'].mean()} \t {df['recall'].mean()} \t {df['precision'].mean()} \t {df['accuracy'].mean()}")
        idx = idx + 1
    
    return

# ================================
# 最终的单个模型实验
# ================================

builder = (
    ExperimentBuilder("exp_base")
    
    .add_features("weighted_common_neighbors")
    .add_feature("node_degree_features", 
                 selected=["degree_u", "degree_v", "degree_diff"])
    .add_features("core_number_features", "clustering_coefficient")
    .add_features("pagerank_features", alpha=0.85, tol=1e-4)
    .add_features("tfidf_cosine_similarity",
                 text_fields=("title", "abstract"), max_features=10000)
    .set_model("random_forest", n_estimators=300, max_depth=10)
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(meta_loader)
    .set_threshold(0.01)
)

result = builder.run()
#test = result[0]['feature_importance'].to_json(orient='index')
#test1 = result[0]['feature_importance']

#result = []
#for dataset in meta_loader.datasets:
#    print(dataset)

#    pipeline = builder.build_and_fit(dataset)
    #pipeline.threshold = threshold
#    result.append(pipeline.evaluate(dataset))

from lib.ge_utils.json_serializer import JSONSerializer

serializer = JSONSerializer(indent=True)
temp = serializer.serialize(result, file_path='./output/result_with_text-0417-1.json')

save_json(result, './output/result_with_text-0417-1.json')
save_json(result, './output/result_without_text-0417.json')

test = load_json('./output/result_with_text-0417-1.json')


