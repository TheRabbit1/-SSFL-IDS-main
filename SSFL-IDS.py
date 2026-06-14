import sys
sys.path.append("utils/")
import csv
import json
import os
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from utils.model_utils import GetNbaIotModel
from utils.creator import CreateDataset, Create_SSFL_IDS_Client, Create_SSFL_IDS_Server
from utils.process_data_utils import GetFeatureFromOpenDataset
from utils.train_utils import TrainWithDataset,PredictWithDisUnknown, \
    TrainWithFeatureLabel, Predict, Metrics, DisUnknown, OneHot2Label, HardLabelVoteHard, HardLabel, GetDeviceClientCnt

def SSFL_IDS(conf, dev, clients, server, test_dataset, open_dataset):
    comm_cnt = conf["comm_cnt"]
    open_idx_set_cnt = conf["open_idx_set_cnt"]
    batchsize = conf["batchsize"]
    train_rounds = conf["train_rounds"]
    dis_rounds = conf["discri_rounds"]
    dist_rounds = conf["dist_rounds"]
    theta = conf["theta"]
    labels = conf["labels"]
    first_train_rounds = conf["first_train_rounds"]
    class_cat = conf["classify_model_out_len"] if conf["classify_model_out_len"] > 1 else 2
    dis_train_cnt = 10000
    start_idx = 0
    end_idx = start_idx + open_idx_set_cnt
    open_len = len(open_dataset)
    result_dir = conf.get("result_dir", "results")
    os.makedirs(result_dir, exist_ok=True)
    metrics_path = os.path.join(result_dir, conf.get("metrics_filename", "ssfl_ids_metrics.csv"))
    summary_path = os.path.join(result_dir, conf.get("summary_filename", "ssfl_ids_summary.json"))
    metric_rows = []

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "round", "accuracy",
            "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted",
            "correct", "total"
        ])

    for e in range(comm_cnt):
        sure_unknown_none = set()
        all_client_hard_label = []
        open_feature, open_label = GetFeatureFromOpenDataset(open_dataset, start_idx, end_idx)
        if open_idx_set_cnt > open_len:
            global_logits = torch.zeros(open_len, len(labels))
        else:
            global_logits = torch.zeros(open_idx_set_cnt, len(labels))
        client_cnt = len(clients)
        participate = 0

        print("Round {} Stage I".format(e+1))

        for c_idx in range(client_cnt):

            print("Client {} Training...".format(c_idx+1))

            cur_client = clients[c_idx]
            cur_train_rounds = train_rounds if e != 0 else first_train_rounds

            if len(cur_client.classify_dataset) == 0:
                continue

            for train_r in range(cur_train_rounds):
                TrainWithDataset(dev, cur_client.classify_dataset, batchsize, cur_client.classify_model,
                                              cur_client.classify_opt, cur_client.hard_label_loss_func)

            if sum(i > 0 for i in cur_client.each_class_cnt) == 1:
                continue
            else:
                participate += 1
            dis_train_feature, _ = GetFeatureFromOpenDataset(open_dataset, 0, dis_train_cnt)

            succ = DisUnknown(dev, cur_client, dis_rounds, batchsize, dis_train_feature, theta)

            if succ == False:
                sure_unknown_none.add(c_idx)

            cur_client_open_feature = open_feature.detach().clone()

            if c_idx not in sure_unknown_none:
                local_logit = PredictWithDisUnknown(dev, cur_client_open_feature,
                                                    cur_client.classify_model, cur_client.classify_model_out_len,
                                                    cur_client.discri_model, cur_client.discri_model_out_len,
                                                    len(labels))
                copy_local_logit = local_logit.detach().clone()

                hard_label = HardLabel(copy_local_logit)
                all_client_hard_label.append(hard_label)

        print()

        global_logits = HardLabelVoteHard(all_client_hard_label, class_cat)

        print("Round {} Stage II".format(e+1))

        for c_idx in range(len(clients)):
            cur_client = clients[c_idx]
            print("Client {} Distillation Training...".format(c_idx+1))

            for r in range(dist_rounds):
                cur_global_logits = global_logits.detach().clone()
                cur_client_open_feature = open_feature.detach().clone()
                if cur_client.classify_model_out_len != 1:
                    TrainWithFeatureLabel(dev, cur_client_open_feature, cur_global_logits, batchsize,
                                                       cur_client.classify_model, cur_client.classify_opt,
                                                       cur_client.hard_label_loss_func)
                else:
                    cur_global_logits = OneHot2Label(cur_global_logits)
                    TrainWithFeatureLabel(dev, cur_client_open_feature, cur_global_logits, batchsize,
                                                       cur_client.classify_model, cur_client.classify_opt,
                                                       cur_client.hard_label_loss_func)
        print()

        print("Server Training...")

        for dist_i in range(dist_rounds):
            cur_global_logits = global_logits.detach().clone()
            server_open_feature = open_feature.detach().clone()
            if server.model_out_len != 1:
                TrainWithFeatureLabel(dev, server_open_feature, cur_global_logits, batchsize,
                                                          server.model, server.dist_opt, server.hard_label_loss_func)
            else:
                cur_global_logits = OneHot2Label(cur_global_logits)
                TrainWithFeatureLabel(dev, server_open_feature, cur_global_logits, batchsize,
                                                          server.model, server.dist_opt, server.hard_label_loss_func)

        test_feature, test_label = test_dataset[:]
        pred_label = Predict(dev, test_feature, server.model, server.model_out_len)
        correct_num, test_acc = Metrics(test_label, pred_label)
        y_true = test_label.cpu().numpy()
        y_pred = pred_label.cpu().numpy()
        test_acc = accuracy_score(y_true, y_pred)
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        row = {
            "round": e + 1,
            "accuracy": test_acc,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "precision_weighted": precision_weighted,
            "recall_weighted": recall_weighted,
            "f1_weighted": f1_weighted,
            "correct": correct_num,
            "total": len(test_label),
        }
        metric_rows.append(row)
        with open(metrics_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                row["round"], row["accuracy"],
                row["precision_macro"], row["recall_macro"], row["f1_macro"],
                row["precision_weighted"], row["recall_weighted"], row["f1_weighted"],
                row["correct"], row["total"]
            ])

        print(
            "Round {} Test Acc = {}, Precision = {}, Recall = {}, F1 = {} ".format(
                e + 1, test_acc, precision_macro, recall_macro, f1_macro
            )
        )
        print()

    best_row = max(metric_rows, key=lambda row: row["accuracy"])
    summary = {
        "final": metric_rows[-1],
        "best_by_accuracy": best_row,
        "config": conf,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved metrics to {}".format(metrics_path))
    print("Saved summary to {}".format(summary_path))

def SSFL_IDS_NBaIoT():
    configs = {
        "comm_cnt": 50,
        "device_client_cnt": 11,
        "private_percent": 0.9,
        "batchsize": 100,
        "iid": False,
        "need_dist": True,
        "open_percent": 0.1,
        "label_lr": 0.0001,
        "dist_lr": 0.0001,
        "discri_lr": 0.0001,
        "train_rounds": 2,
        "discri_rounds": 2,
        "dist_rounds": 5,
        "first_train_rounds": 3,
        "open_idx_set_cnt": 10000,
        "discri_cnt": 10000,
        "dist_T": 0.1,
        "need_SA": False,
        "test_batch_size": 256,
        "label_start_idx": 115,
        "test_round": 1,
        "data_average": True,
        "labels": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "clien_need_dist_opt": False,
        "discri_model_out_len": 1,
        "classify_model_out_len": 11,
        "sample_cnt": 1000,
        "random": True,
        "vote": True,
        "seed": 7,
        "load_data_from_pickle": False,
        "soft_label": False,
        "num_after_float": 4,
        "theta": -1,
        "split": "dile",
        "alpha_of_dile": 0.1,
        "result_dir": "results",
        "metrics_filename": "ssfl_ids_exp1_metrics.csv",
        "summary_filename": "ssfl_ids_exp1_summary.json",
    }

    if configs["seed"] is not None: 
        np.random.seed(configs["seed"])
    
    device_names = [
        "Danmini_Doorbell/", "Ecobee_Thermostat/", "Philips_B120N10_Baby_Monitor/",
        "Provision_PT_737E_Security_Camera/", "Provision_PT_838_Security_Camera/", "SimpleHome_XCS7_1002_WHT_Security_Camera/",
        "SimpleHome_XCS7_1003_WHT_Security_Camera/","Ennio_Doorbell/", "Samsung_SNH_1011_N_Webcam/",
    ]

    device_cnt = len(device_names)

    clients = []
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    client_idx = 0
    test_dataset, private_dataset, open_dataset = CreateDataset(configs, "NBaIoT")

    for d_idx in range(device_cnt):
        cur_device_client_cnt = GetDeviceClientCnt(device_names[d_idx], configs["device_client_cnt"], configs["classify_model_out_len"])
        cur_device_private_datasets = private_dataset[d_idx]
        for i in range(cur_device_client_cnt):
            classify_model_out_len = configs["classify_model_out_len"]
            classify_model = GetNbaIotModel(classify_model_out_len)
            discri_model_out_len = configs["discri_model_out_len"]
            discri_model = GetNbaIotModel(discri_model_out_len)
            client = Create_SSFL_IDS_Client(client_idx, cur_device_private_datasets[i], classify_model, classify_model_out_len,
                                            configs["label_lr"], discri_model, discri_model_out_len, configs["discri_lr"])
            clients.append(client)
            client_idx += 1

    server_model = GetNbaIotModel(configs["classify_model_out_len"])
    server = Create_SSFL_IDS_Server(server_model, configs["classify_model_out_len"], clients, configs["dist_lr"])
    SSFL_IDS(configs, dev, clients, server, test_dataset, open_dataset)

if __name__ == "__main__":
    SSFL_IDS_NBaIoT()
