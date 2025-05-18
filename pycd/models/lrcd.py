import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from joblib import Parallel, delayed
import scipy.sparse as sp

def top_k_concepts(top_k, q_matrix, tmp_set):
    arr = np.array(tmp_set[:, 1], dtype=int)
    counts = np.sum(q_matrix[np.array(tmp_set[:, 1], dtype=int), :], axis=0)
    return np.argsort(counts).tolist()[:-top_k - 1:-1]

def __calculate_doa_k(mas_level, q_matrix, r_matrix, k):
    n_questions, _ = q_matrix.shape
    stu, exer = r_matrix.shape
    numerator = 0
    denominator = 0
    delta_matrix = mas_level[:, k].reshape(-1, 1) > mas_level[:, k].reshape(1, -1)
    question_hask = np.where(q_matrix[:, k] != 0)[0].tolist()
    for j in question_hask:
        row_vector = (r_matrix[:, j].reshape(1, -1) != -1).astype(int)
        column_vector = (r_matrix[:, j].reshape(-1, 1) != -1).astype(int)
        mask = row_vector * column_vector
        delta_r_matrix = r_matrix[:, j].reshape(-1, 1) > r_matrix[:, j].reshape(1, -1)
        I_matrix = r_matrix[:, j].reshape(-1, 1) != r_matrix[:, j].reshape(1, -1)
        numerator_ = np.logical_and(mask, delta_r_matrix)
        denominator_ = np.logical_and(mask, I_matrix)
        numerator += np.sum(delta_matrix * numerator_)
        denominator += np.sum(delta_matrix * denominator_)
    if denominator == 0:
        DOA_k = 0
    else:
        DOA_k = numerator / denominator
    return DOA_k


def __calculate_doa_k_block(mas_level, q_matrix, r_matrix, k, block_size=50):
    n_students, n_skills = mas_level.shape
    n_questions, _ = q_matrix.shape
    numerator = 0
    denominator = 0
    question_hask = np.where(q_matrix[:, k] != 0)[0].tolist()
    for start in range(0, n_students, block_size):
        end = min(start + block_size, n_students)
        mas_level_block = mas_level[start:end, :]
        delta_matrix_block = mas_level[start:end, k].reshape(-1, 1) > mas_level[start:end, k].reshape(1, -1)
        r_matrix_block = r_matrix[start:end, :]
        for j in question_hask:
            row_vector = (r_matrix_block[:, j].reshape(1, -1) != -1).astype(int)
            columen_vector = (r_matrix_block[:, j].reshape(-1, 1) != -1).astype(int)
            mask = row_vector * columen_vector
            delta_r_matrix = r_matrix_block[:, j].reshape(-1, 1) > r_matrix_block[:, j].reshape(1, -1)
            I_matrix = r_matrix_block[:, j].reshape(-1, 1) != r_matrix_block[:, j].reshape(1, -1)
            numerator_ = np.logical_and(mask, delta_r_matrix)
            denominator_ = np.logical_and(mask, I_matrix)
            numerator += np.sum(delta_matrix_block * numerator_)
            denominator += np.sum(delta_matrix_block * denominator_)
    if denominator == 0:
        DOA_k = 0
    else:
        DOA_k = numerator / denominator
    return DOA_k

def degree_of_agreement(mastery_level, doa_list):
    r_matrix = doa_list['r_matrix'].numpy()
    data = doa_list['data']
    q_matrix = doa_list['q_matrix'].numpy()
    know_n = q_matrix.shape[1]
    know_n -= doa_list['know_n']
    if know_n > 30:
        concepts = top_k_concepts(10, q_matrix, data)
        doa_k_list = Parallel(n_jobs=-1)(
            delayed(__calculate_doa_k_block)(mastery_level, q_matrix, r_matrix, k) for k in concepts)
    else:
        doa_k_list = Parallel(n_jobs=-1)(
            delayed(__calculate_doa_k)(mastery_level, q_matrix, r_matrix, k) for k in range(doa_list['know_n'], know_n + doa_list['know_n']))
    doa_k_list = [x for x in doa_k_list if x != 0]
    return np.mean(doa_k_list)

class base_CD(nn.Module):
    def __init__(self):
        super(base_CD, self).__init__()

    def train(self, learning_rate, extractor, inter_func, dataloader, device):
        loss_func = nn.BCELoss()
        optimizer = optim.Adam([{'params': extractor.parameters(),
                                 'lr': learning_rate},
                                {'params': inter_func.parameters(),
                                 'lr': learning_rate}])
        extractor.train()
        inter_func.train()
        epoch_loss = []
        for batch_data in dataloader:
            student_id, exercise_id, q_mask, r = batch_data
            student_id: torch.Tensor = student_id.to(device)
            exercise_id: torch.Tensor = exercise_id.to(device)
            q_mask: torch.Tensor = q_mask.to(device)
            r: torch.Tensor = r.to(device)
            _ = extractor.extract(student_id, exercise_id, 'train')
            student_ts, diff_ts, disc_ts, knowledge_ts = _[:4]
            pred_r = inter_func.compute(student_ts, diff_ts, disc_ts, knowledge_ts, q_mask)
            if len(_) > 4:
                extra_loss = _[4].get('extra_loss', 0)
            else:
                extra_loss = 0
            loss = loss_func(pred_r, r) + extra_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss.append(float(loss.mean()))
        print("average train loss: %.6f" % (float(np.mean(epoch_loss))))
        wandb.log({"train_loss": float(np.mean(epoch_loss))})

    def eval(self, extractor, inter_func, dataloader, device, doa_list):
        loss_func = nn.BCELoss()
        epoch_loss, auc_list, acc_list = [], [], []
        y_pred, y_true = [], []
        for batch_data in dataloader:
            extractor.eval()
            inter_func.eval()
            with torch.no_grad():
                student_id, exercise_id, q_mask, r = batch_data
                student_id: torch.Tensor = student_id.to(device)
                exercise_id: torch.Tensor = exercise_id.to(device)
                q_mask: torch.Tensor = q_mask.to(device)
                r: torch.Tensor = r.to(device)
                _ = extractor.extract(student_id, exercise_id, 'test')
                student_ts, diff_ts, disc_ts, knowledge_ts = _[:4]
                pred_r = inter_func.compute(student_ts, diff_ts, disc_ts, knowledge_ts, q_mask)
                if len(_) > 4:
                    extra_loss = _[4].get('extra_loss', 0)
                else:
                    extra_loss = 0
                l = loss_func(pred_r, r) + extra_loss
                y_pred.extend(pred_r.detach().cpu().tolist())
                y_true.extend(r.tolist())
                epoch_loss.append(float(l.mean()))

        auc_list.append(roc_auc_score(y_true, y_pred))
        acc_list.append(accuracy_score(y_true, np.array(y_pred) >= 0.5))
        stu_mas = inter_func.transform(extractor.update("student"), extractor.update("knowledge"))
        loss_value = float(np.mean(epoch_loss))
        auc_value = round(float(np.mean(auc_list)) * 100, 2)
        acc_value = round(float(np.mean(acc_list)) * 100, 2)
        doa_value = round(degree_of_agreement(stu_mas.detach().cpu().numpy(), doa_list) * 100, 2)
        print("average test loss: %.6f" % (loss_value))
        test_dict = {
            "test_loss": loss_value,
            "auc": auc_value,
            "acc": acc_value,
            "doa": doa_value
        }
        print("auc: %.2f , acc: %.2f , doa: %.2f" % (auc_value, acc_value, doa_value))
        wandb.log(test_dict)



def get_mlp(input_channel, output_channel, dtype, device):
    return nn.Sequential(
        nn.Linear(input_channel, 512, dtype=dtype).to(device),
        nn.PReLU(device=device, dtype=dtype),
        nn.Dropout(0.5),
        nn.Linear(512, 256, dtype=dtype).to(device),
        nn.PReLU(device=device, dtype=dtype),
        nn.Dropout(0.5),
        nn.Linear(256, output_channel, dtype=dtype).to(device)
    )

class extract_fea(nn.Module):
    def __init__(self, dataset, latent_dim, dtype, device):
        super(extract_fea, self).__init__()
        self.latent_dim = latent_dim
        self.dtype = dtype
        self.device = device
        self.emb_map = {}

        train_emb, test_emb = dataset.get_text_embedding(dtype, device)
        self.dict = {
            "train": train_emb,
            "test": test_emb
        }
        self.text_dim = self.dict["train"]["student"].shape[1]
        self.know = get_mlp(self.text_dim, self.latent_dim, dtype, device)
        self.exer = get_mlp(self.text_dim, self.latent_dim, dtype, device)
        self.stu = get_mlp(self.text_dim, self.latent_dim, dtype, device)
        self.disc = get_mlp(self.text_dim, 1, dtype, device)
        self.emb = ...

        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) > 1:
                    nn.init.xavier_normal_(param)

    def extract(self, student_id, exercise_id, type):
        if type == "train":
            self.emb = self.dict["train"]
        else:
            self.emb = self.dict["test"]

        student_ts = self.stu(self.emb["student"])[student_id]
        disc_ts = self.disc(self.emb["disc"])[exercise_id]
        diff_ts = self.exer(self.emb["exercise"])[exercise_id]
        knowledge_ts = self.know(self.emb["knowledge"])

        return student_ts, diff_ts, disc_ts, knowledge_ts

    def update(self, item):
        self.eval()
        self.emb_map["student"] = self.stu(self.emb["student"])
        self.emb_map["knowledge"] = self.know(self.emb["knowledge"])
        return self.emb_map[item]




class PosLinear(nn.Linear):  # 确保权重非负
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight  # relu=max(0,x)
        return F.linear(input, weight, self.bias)

class KANCD_IF(nn.Module):
    def __init__(self, know_n, latent_dim, dropout, device, dtype):
        super(KANCD_IF, self).__init__()
        self.knowledge_num = know_n
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.device = device
        self.dtype = dtype

        self.k_diff_full = PosLinear(self.latent_dim, 1, dtype=dtype).to(self.device)
        self.stat_full = PosLinear(self.latent_dim, 1, dtype=dtype).to(self.device)

        self.score_mlp = nn.Sequential(
            PosLinear(self.knowledge_num, 512, dtype=dtype).to(device),
            nn.Tanh(),
            nn.Dropout(0.5),
            PosLinear(512, 256, dtype=dtype).to(device),
            nn.Tanh(),
            nn.Dropout(0.5),
            PosLinear(256, 1, dtype=dtype).to(device),
            nn.Sigmoid()
        )
        
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

    def compute(self, student_ts, diff_ts, disc_ts, knowledge_ts, q_mask):
        batch, dim = student_ts.size()
        stu_emb = student_ts.view(batch, 1, dim).repeat(1, self.knowledge_num, 1)
        knowledge_emb = knowledge_ts.repeat(batch, 1).view(batch, self.knowledge_num, -1)
        exer_emb = diff_ts.view(batch, 1, dim).repeat(1, self.knowledge_num, 1)

        input_x = torch.sigmoid(disc_ts) * (torch.sigmoid(self.stat_full(stu_emb * knowledge_emb)).view(batch, -1)
                                            - torch.sigmoid(self.k_diff_full(exer_emb * knowledge_emb)).view(batch, -1)) * q_mask
        return self.score_mlp(input_x).view(-1)

    def transform(self, mastery, knowledge):
        self.eval()
        blocks = torch.split(torch.arange(mastery.shape[0]).to(device=self.device), 5)
        mas = []
        for block in blocks:
            batch, dim = mastery[block].size()
            stu_emb = mastery[block].view(batch, 1, dim).repeat(1, self.knowledge_num, 1)
            knowledge_emb = knowledge.repeat(batch, 1).view(batch, self.knowledge_num, -1)
            mas.append(torch.sigmoid(self.stat_full(stu_emb * knowledge_emb)).view(batch, -1))
        return torch.vstack(mas)


class kancd_model(base_CD):
    def __init__(self, dataset, **kwargs):
        super(kancd_model, self).__init__()
        self.dataset = dataset
        _, _, _, _, tr_know_n, to_know_n = dataset.get_num()
        _, q_matrix = dataset.get_q_matrix()
        self.know_n = to_know_n
        self.doa_dict = {
            "r_matrix": dataset.doa_data(),
            "data": dataset.get_response(),
            "q_matrix": q_matrix,
            "know_n": tr_know_n
        }
       
        self.extractor = extract_fea(dataset, kwargs['latent_dim'], kwargs['dtype'], kwargs['device'])
        self.interfunc = KANCD_IF(self.know_n, kwargs['latent_dim'], kwargs['dropout'], kwargs['device'], kwargs['dtype'])

    def train_model(self, batch_size, epoch_num, lr, device):
        train_loader, test_loader = self.dataset.get_iter(batch_size)
        for i in range(epoch_num):
            print("[epoch %d]:" % (i))
            self.train(lr, self.extractor, self.interfunc, train_loader, device)
            self.eval(self.extractor, self.interfunc, test_loader, device, self.doa_dict)


class PosLinear(nn.Linear):  # 确保权重非负
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight  # relu=max(0,x)
        return F.linear(input, weight, self.bias)

class KSCD_IF(nn.Module):
    def __init__(self, know_n, latent_dim, dropout, device, dtype):
        super(KSCD_IF, self).__init__()
        self.knowledge_num = know_n
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.device = device
        self.dtype = dtype

        self.prednet_full1 = PosLinear(self.knowledge_num + self.latent_dim, self.knowledge_num, bias=False,
                                       dtype=dtype).to(self.device)
        self.drop_1 = nn.Dropout(p=dropout)
        self.prednet_full2 = PosLinear(self.knowledge_num + self.latent_dim, self.knowledge_num, bias=False,
                                       dtype=dtype).to(self.device)
        self.drop_2 = nn.Dropout(p=dropout)
        self.prednet_full3 = PosLinear(1 * self.knowledge_num, 1, dtype=dtype).to(self.device)
        
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

    def compute(self, student_ts, diff_ts, disc_ts, knowledge_ts, q_mask):
        stu_ability = torch.mm(student_ts, knowledge_ts.T).sigmoid()
        exer_diff = torch.mm(diff_ts, knowledge_ts.T).sigmoid()
        batch_stu_vector = stu_ability.repeat(1, self.knowledge_num).reshape(stu_ability.shape[0], self.knowledge_num,
                                                                             stu_ability.shape[1])
        batch_exer_vector = exer_diff.repeat(1, self.knowledge_num).reshape(exer_diff.shape[0], self.knowledge_num,
                                                                            exer_diff.shape[1])

        kn_vector = knowledge_ts.repeat(stu_ability.shape[0], 1).reshape(stu_ability.shape[0], self.knowledge_num,
                                                                         self.latent_dim)

        preference = torch.tanh(self.prednet_full1(torch.cat((batch_stu_vector, kn_vector), dim=2)))
        diff = torch.tanh(self.prednet_full2(torch.cat((batch_exer_vector, kn_vector), dim=2)))
        o = torch.sigmoid(self.prednet_full3(preference - diff))

        sum_out = torch.sum(o * q_mask.unsqueeze(2), dim=1)
        count_of_concept = torch.sum(q_mask, dim=1).unsqueeze(1)
        y_pd = sum_out / count_of_concept
        return y_pd.view(-1)

    def transform(self, mastery, knowledge):
        stu_mastery = torch.mm(mastery, knowledge.T).sigmoid()
        return stu_mastery


class kscd_model(base_CD):
    def __init__(self, dataset, **kwargs):
        super(kscd_model, self).__init__()
        self.dataset = dataset
        _, _, _, _, tr_know_n, to_know_n = dataset.get_num()
        _, q_matrix = dataset.get_q_matrix()
        self.know_n = to_know_n
        self.doa_dict = {
            "r_matrix": dataset.doa_data(),
            "data": dataset.get_response(),
            "q_matrix": q_matrix,
            "know_n": tr_know_n
        }
        
        self.extractor = extract_fea(dataset, kwargs['latent_dim'], kwargs['dtype'], kwargs['device'])
        self.interfunc = KSCD_IF(self.know_n, kwargs['latent_dim'], kwargs['dropout'], kwargs['device'], kwargs['dtype'])
        
    def train_model(self, batch_size, epoch_num, lr, device):
        train_loader, test_loader = self.dataset.get_iter(batch_size)
        for i in range(epoch_num):
            print("[epoch %d]:" % (i))
            self.train(lr, self.extractor, self.interfunc, train_loader, device)
            self.eval(self.extractor, self.interfunc, test_loader, device, self.doa_dict)


def get_mlp(input_channel, output_channel, dtype, device):
    return nn.Sequential(
        nn.Linear(input_channel, 512, dtype=dtype).to(device),
        nn.PReLU(device=device, dtype=dtype),
        nn.Dropout(0.5),
        nn.Linear(512, 256, dtype=dtype).to(device),
        nn.PReLU(device=device, dtype=dtype),
        nn.Dropout(0.5),
        nn.Linear(256, output_channel, dtype=dtype).to(device)
    )

class ORCDF_Extractor(nn.Module):
    def __init__(self, dataset, **dict):
        super().__init__()
        
        self.dataset = dataset
        self.latent_dim = dict['latent_dim']
        self.ssl_temp = dict['ssl_temp']
        self.ssl_weight = dict['ssl_weight']
        self.mode = dict['orcdf_mode']
        self.emb_map = {}
        self.device = dict['device']
        self.dtype = dict['dtype']
        self.gcn_layers = dict['gcn_layers']
        self.keep_prob = dict['keep_prob']
        self.gcn_drop = True
        self.graph_dict = ...
        self.tr_stu_n, self.tr_exer_n, self.te_stu_n, self.te_exer_n, self.tr_known, self.known = dataset.get_num()
       
        train_emb, test_emb = dataset.get_text_embedding(self.dtype, self.device)
        self.dict = {
            "train": train_emb,
            "test": test_emb
        }
        self.text_dim = self.dict["train"]["student"].shape[1]
        self.__student_emb = get_mlp(self.text_dim, self.latent_dim, self.dtype, self.device)
        self.__knowledge_emb = get_mlp(self.text_dim, self.latent_dim, self.dtype, self.device)
        self.__exercise_emb = get_mlp(self.text_dim, self.latent_dim, self.dtype, self.device)
        self.__disc_emb = get_mlp(self.text_dim, 1, self.dtype, self.device)
        
        self.concat_layer = nn.Linear(2 * self.latent_dim, self.latent_dim, dtype=self.dtype).to(self.device)

        self.apply(self.initialize_weights)

    def get_graph_dict(self, graph_dict):
        self.graph_dict = graph_dict

    @staticmethod
    def initialize_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.xavier_normal_(module.weight)

    def get_all_emb(self):
        stu_emb, exer_emb, know_emb = (self.__student_emb(self.emb["student"]),
                                       self.__exercise_emb(self.emb["exercise"]),
                                       self.__knowledge_emb(self.emb["knowledge"]))
        
        all_emb = torch.cat([stu_emb, exer_emb, know_emb]).to(self.device)
        return all_emb

    def convolution(self, graph):
        all_emb = self.get_all_emb()
        emb = [all_emb]
        for layer in range(self.gcn_layers):
            all_emb = torch.sparse.mm(self.__graph_drop(graph), all_emb)
            emb.append(all_emb)
        out_emb = torch.mean(torch.stack(emb, dim=1), dim=1)
        print(out_emb.shape)
        return out_emb

    def __common_forward(self, right, wrong):
        all_emb = self.get_all_emb()
        emb = [all_emb]
        right_emb = all_emb
        wrong_emb = all_emb
        for layer in range(self.gcn_layers):
            right_emb = torch.sparse.mm(self.__graph_drop(right), right_emb)
            wrong_emb = torch.sparse.mm(self.__graph_drop(wrong), wrong_emb)
            all_emb = self.concat_layer(torch.cat([right_emb, wrong_emb], dim=1))
            emb.append(all_emb)
        out_emb = torch.mean(torch.stack(emb, dim=1), dim=1)
        return out_emb[:self.student_num], out_emb[self.student_num:self.student_num + self.exercise_num], out_emb[
                                                                                                           self.exercise_num + self.student_num:]

    def __dropout(self, graph, keep_prob):
        if self.gcn_drop and self.training:
            size = graph.size()
            index = graph.indices().t()
            values = graph.values()
            random_index = torch.rand(len(values)) + keep_prob
            random_index = random_index.int().bool()
            index = index[random_index]
            values = values[random_index] / keep_prob
            g = torch.sparse.DoubleTensor(index.t(), values, size)
            return g
        else:
            return graph

    def __graph_drop(self, graph):
        g_dropped = self.__dropout(graph, self.keep_prob)
        return g_dropped

    def extract(self, student_id, exercise_id, type):
        if type == 'train':
            self.student_num, self.exercise_num = self.tr_stu_n, self.tr_exer_n
            self.emb = self.dict['train']
        else:
            self.emb = self.dict['test']
            self.student_num, self.exercise_num = self.te_stu_n, self.te_exer_n
            
        if 'dis' not in self.mode:
            stu_forward, exer_forward, know_forward = self.__common_forward(self.graph_dict['right'],
                                                                            self.graph_dict['wrong'])
            stu_forward_flip, exer_forward_flip, know_forward_flip = self.__common_forward(
                self.graph_dict['right_flip'],
                self.graph_dict['wrong_flip'])
        else:
            out = self.convolution(self.graph_dict['all'])
            stu_forward, exer_forward, know_forward = out[:self.student_num], out[
                                                                            self.student_num:self.student_num + self.exercise_num], out[
                                                                                                                                    self.exercise_num + self.student_num:]


        extra_loss = 0

        def InfoNCE(view1, view2, temperature: float = 1.0, b_cos: bool = False):
            if b_cos:
                view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)

            pos_score = (view1 @ view2.T) / temperature
            score = torch.diag(F.log_softmax(pos_score, dim=1))
            return -score.mean()

        if 'cl' not in self.mode:
            extra_loss = self.ssl_weight * (InfoNCE(stu_forward, stu_forward_flip, temperature=self.ssl_temp)
                                            + InfoNCE(exer_forward, exer_forward_flip,
                                                    temperature=self.ssl_temp))
            # print(extra_loss)
        student_ts = F.embedding(student_id, stu_forward)
        diff_ts = F.embedding(exercise_id, exer_forward)
        knowledge_ts = know_forward
        
        disc_ts = self.__disc_emb(self.emb['exercise'])[exercise_id]
           
        return student_ts, diff_ts, disc_ts, knowledge_ts, {'extra_loss': extra_loss}

    def update(self, item):
        if 'dis' not in self.mode:
            stu_forward, exer_forward, know_forward = self.__common_forward(self.graph_dict['right'],
                                                                            self.graph_dict['wrong'])
        else:
            out = self.convolution(self.graph_dict['all'])
            stu_forward, exer_forward, know_forward = (out[:self.student_num],
                                                       out[self.student_num:self.student_num + self.exercise_num],
                                                       out[self.exercise_num + self.student_num:])

        student_ts = stu_forward
        knowledge_ts = know_forward

        self.emb_map["student"] = student_ts
        self.emb_map["knowledge"] = knowledge_ts
        return self.emb_map[item]
    
    def get_flip_graph(self, flag):
        def get_flip_data(data):
            import numpy as np
            np_response_flip = data.copy()
            column = np_response_flip[:, 2]
            probability = np.random.choice([True, False], size=column.shape,
                                           p=[self.graph_dict['flip_ratio'], 1 - self.graph_dict['flip_ratio']])
            #按照self.graph_dict['flip_ratio']的概率分配true或者false
            column[probability] = 1 - column[probability]#true则被反转
            np_response_flip[:, 2] = column
            return np_response_flip

        response_flip = get_flip_data(self.graph_dict['response'])
        se_graph_right_flip, se_graph_wrong_flip = [self.__create_adj_se(response_flip, flag,is_subgraph=True)[i] for i in
                                                    range(2)]
        ek_graph = self.graph_dict['Q_Matrix']
        self.graph_dict['right_flip'], self.graph_dict['wrong_flip'] = self.__final_graph(se_graph_right_flip,
                                                                                          ek_graph, flag), self.__final_graph(
            se_graph_wrong_flip, ek_graph, flag)

    @staticmethod
    def __get_csr(rows, cols, shape):
        values = np.ones_like(rows, dtype=np.float64)
        return sp.csr_matrix((values, (rows, cols)), shape=shape)
    
    @staticmethod
    def __sp_mat_to_sp_tensor(sp_mat):
        coo = sp_mat.tocoo().astype(np.float64)
        indices = torch.from_numpy(np.asarray([coo.row, coo.col]))
        return torch.sparse_coo_tensor(indices, coo.data, coo.shape, dtype=torch.float64).coalesce()
    
    def __create_adj_se(self, np_response, flag, is_subgraph=False):
        if flag == 'train':
            self.student_num, self.exercise_num, _, _, _, _ = self.dataset.get_num()
        else:
            _, _, self.student_num, self.exercise_num, _, _ = self.dataset.get_num()
        
        if is_subgraph:

            train_stu_right = np_response[np_response[:, 2] == 1, 0]
            train_exer_right = np_response[np_response[:, 2] == 1, 1]
            train_stu_wrong = np_response[np_response[:, 2] == 0, 0]
            train_exer_wrong = np_response[np_response[:, 2] == 0, 1]

            adj_se_right = self.__get_csr(train_stu_right, train_exer_right,
                                          shape=(self.student_num, self.exercise_num))
            adj_se_wrong = self.__get_csr(train_stu_wrong, train_exer_wrong,
                                          shape=(self.student_num, self.exercise_num))
            return adj_se_right.toarray(), adj_se_wrong.toarray()

        else:
            response_stu = np_response[:, 0]
            response_exer = np_response[:, 1]
            adj_se = self.__get_csr(response_stu, response_exer, shape=(self.student_num, self.exercise_num))
            return adj_se.toarray()

    def __final_graph(self, se, ek, flag):
        if flag == 'train':
            self.student_num, self.exercise_num, _, _, _, self.knowledge_num = self.dataset.get_num()
        else:
            _, _, self.student_num, self.exercise_num, _, self.knowledge_num = self.dataset.get_num()
        
        sek_num = self.student_num + self.exercise_num + self.knowledge_num
        se_num = self.student_num + self.exercise_num
        tmp = np.zeros(shape=(sek_num, sek_num))
        tmp[:self.student_num, self.student_num:se_num] = se
        tmp[self.student_num:se_num, se_num:sek_num] = ek
        graph = tmp + tmp.T + np.identity(sek_num)
        graph = sp.csr_matrix(graph)

        rowsum = np.array(graph.sum(1))
        d_inv = np.power(rowsum, -0.5).flatten()
        d_inv[np.isinf(d_inv)] = 0.
        d_mat_inv = sp.diags(d_inv)
        norm_adj_tmp = d_mat_inv.dot(graph)
        adj_matrix = norm_adj_tmp.dot(d_mat_inv)
        return self.__sp_mat_to_sp_tensor(adj_matrix).to(self.device)
    

class orcdf_model(base_CD):
    def __init__(self, dataset, **kwargs):
        super(orcdf_model, self).__init__()
        self.dataset = dataset
        self.flip_ratio = kwargs['flip_ratio']  
        self.inter = kwargs['inter'] 
        self.orcdf_mode = kwargs['orcdf_mode'] 
        self.device = kwargs['device'] 
        _, _, _, _, tr_know_n, to_know_n = dataset.get_num()
        _, q_matrix = dataset.get_q_matrix()

        self.know_n = to_know_n
        
        self.doa_dict = {
            "r_matrix": dataset.doa_data(),
            "data": dataset.get_response(),
            "q_matrix": q_matrix,
            "know_n": tr_know_n
        }
        
        self.extractor = ORCDF_Extractor(dataset, **kwargs)
        if self.inter == 'kancd':
            self.interfunc = KANCD_IF(self.know_n, kwargs['latent_dim'], kwargs['dropout'], kwargs['device'], kwargs['dtype'])
        elif self.inter == 'kscd':
            self.interfunc = KSCD_IF(self.know_n, kwargs['latent_dim'], kwargs['dropout'], kwargs['device'], kwargs['dtype'])
    
    @staticmethod
    def __get_csr(rows, cols, shape):
        values = np.ones_like(rows, dtype=np.float64)
        return sp.csr_matrix((values, (rows, cols)), shape=shape)
    
    @staticmethod
    def __sp_mat_to_sp_tensor(sp_mat):
        coo = sp_mat.tocoo().astype(np.float64)
        indices = torch.from_numpy(np.asarray([coo.row, coo.col]))
        return torch.sparse_coo_tensor(indices, coo.data, coo.shape, dtype=torch.float64).coalesce()
    
    def __create_adj_se(self, np_response, flag, is_subgraph=False):
        if flag == 'train':
            self.student_num, self.exercise_num, _, _, _, _ = self.dataset.get_num()
        else:
            _, _, self.student_num, self.exercise_num, _, _ = self.dataset.get_num()
        
        if is_subgraph:
            if self.orcdf_mode == 'R':
                return np.zeros(shape=(self.student_num, self.exercise_num)), np.zeros(
                    shape=(self.student_num, self.exercise_num))

            train_stu_right = np_response[np_response[:, 2] == 1, 0]
            train_exer_right = np_response[np_response[:, 2] == 1, 1]
            train_stu_wrong = np_response[np_response[:, 2] == 0, 0]
            train_exer_wrong = np_response[np_response[:, 2] == 0, 1]

            adj_se_right = self.__get_csr(train_stu_right, train_exer_right,
                                          shape=(self.student_num, self.exercise_num))
            adj_se_wrong = self.__get_csr(train_stu_wrong, train_exer_wrong,
                                          shape=(self.student_num, self.exercise_num))
            return adj_se_right.toarray(), adj_se_wrong.toarray()

        else:
            if self.orcdf_mode == 'R':
                return np.zeros(shape=(self.student_num, self.exercise_num))
            response_stu = np_response[:, 0]
            response_exer = np_response[:, 1]
            adj_se = self.__get_csr(response_stu, response_exer, shape=(self.student_num, self.exercise_num))
            return adj_se.toarray()

    def __final_graph(self, se, ek, flag):
        if flag == 'train':
            self.student_num, self.exercise_num, _, _, _, self.knowledge_num = self.dataset.get_num()
        else:
            _, _, self.student_num, self.exercise_num, _, self.knowledge_num = self.dataset.get_num()
        
        sek_num = self.student_num + self.exercise_num + self.knowledge_num
        se_num = self.student_num + self.exercise_num
        tmp = np.zeros(shape=(sek_num, sek_num))
        tmp[:self.student_num, self.student_num:se_num] = se
        tmp[self.student_num:se_num, se_num:sek_num] = ek
        graph = tmp + tmp.T + np.identity(sek_num)
        graph = sp.csr_matrix(graph)

        rowsum = np.array(graph.sum(1))
        d_inv = np.power(rowsum, -0.5).flatten()
        d_inv[np.isinf(d_inv)] = 0.
        d_mat_inv = sp.diags(d_inv)
        norm_adj_tmp = d_mat_inv.dot(graph)
        adj_matrix = norm_adj_tmp.dot(d_mat_inv)
        return self.__sp_mat_to_sp_tensor(adj_matrix).to(self.device)
    
    def train_model(self, batch_size, epoch_num, lr, device):
        tr_res, te_res = self.dataset.orcdf_response()
        
        train_loader, test_loader = self.dataset.get_iter(batch_size)
        ek_graph1, ek_graph2 = self.dataset.get_q_matrix()

        se_graph_right1, se_graph_wrong1 = [self.__create_adj_se(tr_res, 'train', is_subgraph=True)[i] for i in range(2)]
        se_graph1 = self.__create_adj_se(tr_res, 'train', is_subgraph=False)

        se_graph_right2, se_graph_wrong2 = [self.__create_adj_se(te_res, 'test', is_subgraph=True)[i] for i in range(2)]
        se_graph2 = self.__create_adj_se(te_res, 'test', is_subgraph=False)

        if self.flip_ratio:
            def get_flip_data():
                np_response_flip = tr_res
                column = np_response_flip[:, 2]
                probability = np.random.choice([True, False], size=column.shape,
                                               p=[self.flip_ratio, 1 - self.flip_ratio])
                column[probability] = 1 - column[probability]
                np_response_flip[:, 2] = column
                return np_response_flip

        graph_dict_train = {
            'right': self.__final_graph(se_graph_right1, ek_graph1, 'train'),
            'wrong': self.__final_graph(se_graph_wrong1, ek_graph1, 'train'),
            'response': tr_res,
            'Q_Matrix': ek_graph1,
            'flip_ratio': self.flip_ratio,
            'all': self.__final_graph(se_graph1, ek_graph1, 'train'),
        }
        graph_dict_test = {
            'right': self.__final_graph(se_graph_right2, ek_graph2, 'test'),
            'wrong': self.__final_graph(se_graph_wrong2, ek_graph2, 'test'),
            'response': te_res,
            'Q_Matrix': ek_graph2,
            'flip_ratio': self.flip_ratio,
            'all': self.__final_graph(se_graph2, ek_graph2, 'test'),
        }

        for i in range(epoch_num):
            print("[epoch %d]:" % (i))
            self.extractor.get_graph_dict(graph_dict_train)
            self.extractor.get_flip_graph('train')
            self.train(lr, self.extractor, self.interfunc, train_loader, device)
            self.extractor.get_graph_dict(graph_dict_test)
            self.extractor.get_flip_graph('test')
            self.eval(self.extractor, self.interfunc, test_loader, device, self.doa_dict)

# Dataset
import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import json
import random

class DATA_SET:
    def __init__(self, train_list, test_list) -> None:
        self.train_file = train_list
        self.test_file = test_list
        
    def get_response(self):
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.test_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/response.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/response.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        data = pd.concat(dfs, ignore_index=True)
        data = data.to_numpy()
        return data
    
    def orcdf_response(self):
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.train_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/response.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/response.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        train_data = pd.concat(dfs, ignore_index=True)
        train_data = train_data.to_numpy()
        
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.test_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/orginal_train.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/orginal_train.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        test_data = pd.concat(dfs, ignore_index=True)
        test_data = test_data.to_numpy()
        return train_data, test_data
    
    def doa_data(self):
        _, _, stu_n, exer_n, _, _ = self.get_num()
        r_matrix = -1 * torch.ones(stu_n, exer_n)
        train_data, test_data = self.get_orginal_data()
        for _, row in test_data.iterrows():
            student_id = row[0]
            exercise_id = row[1]
            score = row[2]
            r_matrix[int(student_id), int(exercise_id)] = int(score)
        for _, row in train_data.iterrows():
            student_id = row[0]
            exercise_id = row[1]
            score = row[2]
            r_matrix[int(student_id), int(exercise_id)] = int(score)
        return r_matrix
    
    def get_num(self):
        train_stu_n, train_exer_n, total_know_n, test_stu_n, test_exer_n, train_know_n = 0, 0, 0, 0, 0, 0
        for file in self.train_file:
            with open(file + "/data.json", 'r') as json_file:
                df = json.load(json_file)
                train_stu_n += df["student_num"]
                train_exer_n += df["exercise_num"]
                total_know_n += df["knowledge_num"]
                train_know_n = total_know_n
        for file in self.test_file:
            with open(file + "/data.json", 'r') as json_file:
                df = json.load(json_file)
                test_stu_n += df["student_num"]
                test_exer_n += df["exercise_num"]
                total_know_n += df["knowledge_num"]
        return train_stu_n, train_exer_n, test_stu_n, test_exer_n, train_know_n, total_know_n
    
    def get_text_embedding(self, dtype, device):
        knowledge_emb, student_emb, exercise_emb = [], [], []
        for file in self.train_file:
            know_emb = pd.read_csv(file + "/know_embedding.csv", header=None)
            knowledge_emb.append(torch.tensor(know_emb.values, dtype=dtype, device=device))
            stu_emb = pd.read_csv(file + "/stu_embedding.csv", header=None)
            student_emb.append(torch.tensor(stu_emb.values, dtype=dtype, device=device))
            exer_emb = pd.read_csv(file + "/exer_embedding.csv", header=None)
            exercise_emb.append(torch.tensor(exer_emb.values, dtype=dtype, device=device))
        total_student_emb = torch.cat(student_emb, dim=0)
        total_exercise_emb = torch.cat(exercise_emb, dim=0)
        
        student_emb, exercise_emb = [], []
        for file in self.test_file:
            know_emb = pd.read_csv(file + "/know_embedding.csv", header=None)
            knowledge_emb.append(torch.tensor(know_emb.values, dtype=dtype, device=device))
            stu_emb = pd.read_csv(file + "/stu_embed_test.csv", header=None)
            student_emb.append(torch.tensor(stu_emb.values, dtype=dtype, device=device))
            exer_emb = pd.read_csv(file + "/exer_embed_test.csv", header=None)
            exercise_emb.append(torch.tensor(exer_emb.values, dtype=dtype, device=device))
        knowledge_emb = torch.cat(knowledge_emb, dim=0)
        student_emb = torch.cat(student_emb, dim=0)
        exercise_emb = torch.cat(exercise_emb, dim=0)
        train_data_emb = {
            "student": total_student_emb,
            "exercise": total_exercise_emb,
            "disc": total_exercise_emb,
            "knowledge": knowledge_emb
        }
        test_data_emb = {
            "student": student_emb,
            "exercise": exercise_emb,
            "disc": exercise_emb,
            "knowledge": knowledge_emb
        }
        return train_data_emb, test_data_emb
    
    def get_data(self):
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.train_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/response.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/response.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        train_data = pd.concat(dfs, ignore_index=True)
        
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.test_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/test_response.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/test_response.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        test_data = pd.concat(dfs, ignore_index=True)
        return train_data, test_data
    
    def get_orginal_data(self):
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.test_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/orginal_train.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/orginal_train.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        train_data = pd.concat(dfs, ignore_index=True)
        
        dfs = []
        add_stu_num, add_exer_num = 0, 0
        for index, file in enumerate(self.test_file):
            if index == 0:
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num, add_exer_num = json_f["student_num"], json_f["exercise_num"]
                df = pd.read_csv(file + "/test_response.csv", header=None)
                dfs.append(df)
            else:
                df = pd.read_csv(file + "/test_response.csv", header=None)
                df.iloc[:, 0] += add_stu_num
                df.iloc[:, 1] += add_exer_num
                with open(file + "/data.json", 'r') as json_file:
                    json_f = json.load(json_file)
                add_stu_num += json_f["student_num"]
                add_exer_num += json_f["exercise_num"]
                dfs.append(df)
        test_data = pd.concat(dfs, ignore_index=True)
        return train_data, test_data
    
    def get_q_matrix(self):
        _, train_exer_n, _, test_exer_n, _, total_know_n = self.get_num()
        train_q_matrix = torch.zeros(size=(train_exer_n, total_know_n))
        test_q_matrix = torch.zeros(size=(test_exer_n, total_know_n))
        tr_exer_n, te_exer_n, know_n = 0, 0, 0
        for file in self.train_file:
            qf = pd.read_csv(file + "/q_matrix.csv", header=None)
            q_matrix = torch.tensor(qf.values)
            exer, know = q_matrix.shape
            train_q_matrix[tr_exer_n:tr_exer_n + exer, know_n:know_n + know] = q_matrix
            with open(file + "/data.json", 'r') as json_file:
                df = json.load(json_file)
                tr_exer_n += df["exercise_num"]
                know_n += df["knowledge_num"]
        for file in self.test_file:
            qf = pd.read_csv(file + "/q_matrix.csv", header=None)
            q_matrix = torch.tensor(qf.values)
            exer, know = q_matrix.shape
            test_q_matrix[te_exer_n:te_exer_n + exer, know_n:know_n + know] = q_matrix
            with open(file + "/data.json", 'r') as json_file:
                df = json.load(json_file)
                te_exer_n += df["exercise_num"]
                know_n += df["knowledge_num"]
        return train_q_matrix, test_q_matrix
    
    def get_iter(self, batch_size):
        train_q_matrix, test_q_matrix = self.get_q_matrix()
        train_data, test_data = self.get_data()
        user = train_data.iloc[:, 0]
        item = train_data.iloc[:, 1]
        score = train_data.iloc[:, 2]
        train_dataset = TensorDataset(
            torch.tensor(user.apply(int), dtype=torch.int64),
            torch.tensor(item.apply(int), dtype=torch.int64),
            train_q_matrix[np.array(item, dtype=int), :],
            torch.tensor(score, dtype=torch.float64)
        )
        user = test_data.iloc[:, 0]
        item = test_data.iloc[:, 1]
        score = test_data.iloc[:, 2]
        test_dataset = TensorDataset(
            torch.tensor(user.apply(int), dtype=torch.int64),
            torch.tensor(item.apply(int), dtype=torch.int64),
            test_q_matrix[np.array(item, dtype=int), :],
            torch.tensor(score, dtype=torch.float64)
        )
        return DataLoader(train_dataset, batch_size=batch_size, shuffle=True), DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

