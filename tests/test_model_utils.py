"""
model_utils.py のテスト

実行方法（リポジトリの一番上のフォルダで）:
    python -m pytest
"""

from model_utils import smiles_to_graph
import torch
from rdkit import Chem
from pathlib import Path
from model_utils import smiles_to_graph, CPIRegressor, predict_gnn
import pytest



def test_smiles_to_graph_shape():
    # エタノール（CCO）: 重原子3個、結合2本
    # 水素はグラフの原子に含めない（GetTotalNumHs で原子の特徴量として持つ）
    data = smiles_to_graph("CCO")

    assert data.x.shape == (3, 6)            # [原子数, 原子の特徴量6次元]
    assert data.edge_index.shape == (2, 4)   # 結合1本を両方向の2本として持つ → 2本×2
    assert data.edge_type.shape == (4, 1)    # [結合数×2, 結合次数1次元]
    assert data.global_feat.shape == (1, 7)  # [1, 分子記述子7次元]

def test_smiles_to_graph_invalid():
    # RDKitが解釈できない文字列は None を返す
    assert smiles_to_graph("abc") is None   # SMILESとして意味をなさない文字列
    assert smiles_to_graph("C1CC") is None  # 環が閉じていない（1で開いた環に対応する1がない）

# DiffDock検証で使ったSMILES（diffdock_support.ipynb から転記）
# 違いは [C@@H] / [C@H] の1か所のみ
JQ1_S = "Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@@H](CC(=O)OC(C)(C)C)c1nnc(C)n1-2"
JQ1_R = "Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@H](CC(=O)OC(C)(C)C)c1nnc(C)n1-2"

def test_smiles_to_graph_stereoisomers_identical():
    # 既知の限界を仕様として残すテスト:
    # 原子の特徴量にキラリティが入っていないため、鏡像異性体は同じグラフになる
    # 立体化学を特徴量に加えたら、このテストは落ちる（落ちるのが正しい）ので書き換える

    # 前提の確認: 2つは立体だけが違う、別の分子である
    assert Chem.CanonSmiles(JQ1_S) != Chem.CanonSmiles(JQ1_R)
    assert Chem.CanonSmiles(JQ1_S, useChiral=0) == Chem.CanonSmiles(JQ1_R, useChiral=0)

    g_s = smiles_to_graph(JQ1_S)
    g_r = smiles_to_graph(JQ1_R)

    assert torch.equal(g_s.x, g_r.x)
    assert torch.equal(g_s.edge_index, g_r.edge_index)
    assert torch.equal(g_s.edge_type, g_r.edge_type)
    assert torch.equal(g_s.global_feat, g_r.global_feat)

# ===== 学習済みモデルを使うテスト =====

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "app_artifacts"

# DiffDock検証で使ったtop_pred（Valの予測値1位）
TOP_PRED_SMILES = "CCS(=O)(=O)Cc1ccc(Oc2ccc(F)cc2F)c(-c2cn(C)c(=O)c3cc(-c4cc(C)c(OCCO)c(C)c4)oc23)c1"
TOP_PRED_EXPECTED = 9.2910


def load_gnn_artifacts():
    """app.py の load_artifacts() と同じ読み方で、GNNの予測に必要なものを読む"""
    gnn_model = CPIRegressor()
    gnn_model.load_state_dict(torch.load(ARTIFACT_DIR / "best_model.pt", map_location="cpu"))
    gnn_model.eval()

    scaler = torch.load(ARTIFACT_DIR / "global_scaler.pt", map_location="cpu")
    global_mean, global_std = scaler["mean"], scaler["std"]

    protein_vector = torch.load(ARTIFACT_DIR / "protein_vector.pt", map_location="cpu")

    return gnn_model, global_mean, global_std, protein_vector

def test_predict_gnn_top_pred():
    # 学習済みモデル＋app_artifacts が、記録どおりの予測値を返すか
    # モデルや標準化パラメータが差し替わると、この値がずれて気づける
    # （10月にアプリのモデルが古いことにハッシュで気づいた件の、自動版）
    gnn_model, global_mean, global_std, protein_vector = load_gnn_artifacts()

    pred = predict_gnn(TOP_PRED_SMILES, gnn_model, global_mean, global_std, protein_vector)

    assert pred == pytest.approx(TOP_PRED_EXPECTED, abs=1e-3)