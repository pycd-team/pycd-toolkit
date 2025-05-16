# pycd/models/init_model.py
import torch
import argparse
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_model(args, concept_count, exercise_count, user_count):
    """
    根据模型名称创建相应的模型实例和参数
    
    参数:
        args: 命令行参数
        concept_count: 知识点数量
        exercise_count: 习题数量
        user_count: 用户数量
        
    返回:
        model: 模型实例
        model_params: 用于记录的模型参数
        optimizer: 优化器实例
    """
    model_name = args.model_name
    
    if model_name == 'kancd':
        from pycd.models.kancd import KaNCD
        
        model = KaNCD(
            n_concepts=concept_count,
            n_exercises=exercise_count,
            n_students=user_count,
            emb_dim=args.emb_dim,
            mf_type=args.mf_type,
            hidden_dims=(args.hidden_dims1, args.hidden_dims2),
            dropout=(args.dropout1, args.dropout2)
        )
        
        model_params = {
            'hidden_dims': (args.hidden_dims1, args.hidden_dims2),
            'dropout': (args.dropout1, args.dropout2),
            'emb_dim': args.emb_dim,
            'mf_type': args.mf_type,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    elif model_name == 'irt':
        from pycd.models.irt import IRT
        
        model = IRT(
            n_students=user_count,
            n_exercises=exercise_count,
            value_range=args.value_range,
            a_range=args.a_range
        )
        
        model_params = {
            'value_range': args.value_range,
            'a_range': args.a_range,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.irt_net.parameters(), lr=args.lr)

    elif model_name == 'mirt':
        from pycd.models.mirt import MIRT
        
        model = MIRT(
            n_students=user_count,
            n_exercises=exercise_count,
            n_concepts=args.latent_dim,
            a_range=args.a_range
        )
        
        model_params = {
            'latent_dim': args.latent_dim,
            'a_range': args.a_range,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.mirt_net.parameters(), lr=args.lr)

    elif model_name == 'neuralcdm':
        from pycd.models.neuralcdm import NeuralCDM
        
        model = NeuralCDM(
            n_concepts=concept_count,
            n_exercises=exercise_count,
            n_students=user_count,
            hidden_dims=(args.hidden_dims1, args.hidden_dims2),
            dropout=(args.dropout1, args.dropout2)
        )
        
        model_params = {
            'hidden_dims': (args.hidden_dims1, args.hidden_dims2),
            'dropout': (args.dropout1, args.dropout2),
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'kscd':
        from pycd.models.kscd import KSCD
        
        model = KSCD(
            n_students=user_count,
            n_exercises=exercise_count,
            n_concepts=concept_count,
            emb_dim=args.emb_dim
        )
        
        model_params = {
            'emb_dim': args.emb_dim,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'icdm':
        from pycd.models.icdm import ICDM
        config = vars(args)

        #print(config)
        model = ICDM(stu_num=user_count, prob_num=exercise_count, know_num=concept_count,
                    dim=config['dim'], device=config['device'], gcn_layers=config['gcnlayers'],
                    weight_reg=config['weight_reg'],
                    graph=config['graph_dict'], agg_type=config['agg_type'], cdm_type=config['cdm_type'],
                    khop=config['khop'])

        model_params = {
            'dim': args.dim,
            'lr': args.lr,
            'gcn_layers':args.gcnlayers,
            'weight_reg':args.weight_reg,
            'agg_type':args.agg_type,
            'cdm_type':args.cdm_type,
            'khop':args.khop,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
 
        optimizer = None 

    elif model_name == 'hypercdm':
        from pycd.models.hypercdm import HyperCDM

        model = HyperCDM(
            student_num=user_count,
            exercise_num=exercise_count,
            knowledge_num=concept_count,
            feature_dim=args.feature_dim,
            emb_dim=args.emb_dim,
            layers=args.layers,  # 默认 3~5
            device=device
        )

        model_params = {
            'feature_dim': args.feature_dim,
            'emb_dim': args.emb_dim,
            'layers': args.layers,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }

        optimizer = None
        
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    
    return model, model_params, optimizer