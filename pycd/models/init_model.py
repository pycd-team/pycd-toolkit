# pycd/models/init_model.py
import torch


def _math_training(args, model, options):
    model_params = dict(options, lr=args.lr, batch_size=args.batch_size,
                        epochs=args.epochs, fold=args.fold)
    if hasattr(args, 'tf32'):
        model_params['tf32'] = args.tf32
    model_params['lr_schedule'] = getattr(args, 'lr_schedule', 'val_auc')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    return model, model_params, optimizer


def create_model(args, concept_count, exercise_count, user_count):
    """
    Create the corresponding model instance and parameters based on the model name.

    Parameters:
        args: command-line arguments
        concept_count: number of knowledge concepts
        exercise_count: number of exercises
        user_count: number of users

    Returns:
        model: model instance
        model_params: model parameters used for logging
        optimizer: optimizer instance
    """
    model_name = args.model_name

    if model_name == 'dina':
        from pycd.models.dina import DINA
        
        model = DINA(
            user_num=user_count,
            item_num=exercise_count,
            hidden_dim=args.hidden_dim,
            concept_dim=concept_count,
            ste=bool(args.ste)
        )

        model_params = {
            'hidden_dim': args.hidden_dim,
            'concept_dim': concept_count,
            'ste': bool(args.ste),
            'max_slip': args.max_slip if hasattr(args, 'max_slip') else 0.4,
            'max_guess': args.max_guess if hasattr(args, 'max_guess') else 0.4,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.dina_net.parameters(), lr=args.lr)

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

    elif model_name == 'kancd':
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

    elif model_name == 'cscd':
        from pycd.data.embeddings import load_embeddings
        from pycd.models.cscd import CSCD

        features = load_embeddings(args.data_dir, model_name, exercise_count, concept_count)
        options = dict(emb_dim=args.emb_dim)
        model = CSCD(user_count, exercise_count, concept_count, features["a_matrix"], **options)
        return _math_training(args, model.to(args.device), options)

    elif model_name == 'sacd':
        from pycd.data.embeddings import load_embeddings
        from pycd.models.sacd import SACD

        features = load_embeddings(args.data_dir, model_name, exercise_count, concept_count)
        options = dict(
            emb_dim=args.emb_dim,
            hidden_dims=(args.hidden_dims1, args.hidden_dims2),
            dropout=(args.dropout1, args.dropout2),
            gamma_concept=args.gamma_concept,
            gamma_question=args.gamma_question,
            lambda_align=args.lambda_align,
            regularization_weight=args.regularization_weight,
        )
        model = SACD(user_count, features, **options).to(args.device)
        return _math_training(args, model, options)

    elif model_name == 'kan2cd':
        from pycd.models.kan2cd import KAN2CD

        kan_params = {
            'grid_size': getattr(args, 'grid_size', 5),
            'spline_order': getattr(args, 'spline_order', 3),
            'scale_noise': getattr(args, 'scale_noise', 0.1),
            'scale_base': getattr(args, 'scale_base', 1.0),
            'scale_spline': getattr(args, 'scale_spline', 1.0),
            'grid_eps': getattr(args, 'grid_eps', 0.02),
        }
        model = KAN2CD(
            n_students=user_count,
            n_exercises=exercise_count,
            n_concepts=concept_count,
            **kan_params
        )

        model_params = {
            'grid_size': getattr(args, 'grid_size', 5),
            'spline_order': getattr(args, 'spline_order', 3),
            'scale_noise': getattr(args, 'scale_noise', 0.1),
            'scale_base': getattr(args, 'scale_base', 1.0),
            'scale_spline': getattr(args, 'scale_spline', 1.0),
            'grid_eps': getattr(args, 'grid_eps', 0.02),
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)


    elif model_name == 'rmcd':
        from pycd.models.rmcd import RMCD

        model = RMCD(
            student_num=user_count,
            exercise_num=exercise_count,
            knowledge_num=concept_count,
            hetero_data=args.rmcd_graph,
            emb_dim=getattr(args, 'emb_dim', 128),
            num_layers=getattr(args, 'num_layers', 1),
            num_experts=getattr(args, 'num_experts', 2),
            moe_loss_weight=getattr(args, 'moe_loss_weight', 0.3),
            edge_init_noise=getattr(args, 'edge_init_noise', 0.05),
        )
        model_params = {
            'emb_dim': getattr(args, 'emb_dim', 128),
            'num_layers': getattr(args, 'num_layers', 1),
            'num_experts': getattr(args, 'num_experts', 2),
            'moe_loss_weight': getattr(args, 'moe_loss_weight', 0.3),
            'edge_init_noise': getattr(args, 'edge_init_noise', 0.05),
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'h2cd':
        from pycd.data.embeddings import load_embeddings
        from pycd.models.h2cd import H2CD

        features = load_embeddings(args.data_dir, model_name, exercise_count, concept_count)
        options = dict(
            emb_dim=args.emb_dim, feature_dim=args.feature_dim,
            layers=args.layers, sq_layers=args.sq_layers,
            graph_dropout=args.graph_dropout,
        )
        model = H2CD(user_count, features, device=args.device, **options)
        return _math_training(args, model, options)

    elif model_name == 'rcd':  # Mingliang Hou, 2025-05-25, add the rcd model import.
        from pycd.models.rcd import RCD
        from pycd.data.graph_utils import construct_local_map,ensure_rcd_graph_files
        ensure_rcd_graph_files(args.dataset, args.base_dir)
        args.gpu = 0 
        local_map = construct_local_map(args.dataset, args.base_dir)

        model = RCD(args, local_map)

        model_params = {
            'knowledge_n': args.knowledge_n,
            'exer_n': args.exer_n,
            'student_n': args.student_n,
            'emb_dim': args.emb_dim,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'icdm':
        from pycd.models.icdm import ICDM

        model = ICDM(stu_num=user_count,
                    prob_num=exercise_count,
                    know_num=concept_count,
                    dim=args.dim,
                    device=args.device,
                    gcn_layers=args.gcnlayers,
                    weight_reg=args.weight_reg,
                    graph=args.graph_dict,
                    agg_type=args.agg_type,
                    cdm_type=args.cdm_type,
                    khop=args.khop,
                    legacy_graph_layers=getattr(args, 'legacy_graph_layers', False))

        # Build IGNet with adjacency matrix from training data
        model.build(args.np_train)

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

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'disengcd':
        if getattr(args, 'disengcd_legacy_junyi', False):
            raise ValueError(
                'Junyi diagnostics moved to '
                'reproduction.legacy.disengcd_legacy_junyi.create_junyi_diagnostic'
            )
        from pycd.models.disengcd import DisenGCD
        model = DisenGCD(args=args)
        model_params = {
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        architecture_parameters = model.FusionLayer1.alphas()
        architecture_parameter_ids = {id(p) for p in architecture_parameters}
        weight_parameters = [
            p for p in model.parameters() if id(p) not in architecture_parameter_ids
        ]
        optimizer = [
            torch.optim.Adam(
                weight_parameters, lr=args.lr,
                weight_decay=args.weight_decay,
            ),
            torch.optim.Adam(architecture_parameters, lr=args.alr),
        ]

    elif model_name == 'orcdf':
        from pycd.models.orcdf import ORCDF

        model = ORCDF(
            student_num=user_count,
            exercise_num=exercise_count,
            knowledge_num=concept_count,
            latent_dim=args.latent_dim,
            hidden_dims=[args.hidden_dims1, args.hidden_dims2],
            ssl_temp=args.ssl_temp,
            ssl_weight=args.ssl_weight,
            flip_ratio=args.flip_ratio,
            gcn_layers=args.gcn_layers,
            keep_prob=args.keep_prob,
            dtype= args.dtype,
            if_type=args.if_type, #Interaction Function, here only use kancd
            device=args.device
        )

        model_params = {
            "latent_dim": args.latent_dim,
            "hidden_dims": [args.hidden_dims1, args.hidden_dims2],
            "ssl_temp": args.ssl_temp,
            "ssl_weight": args.ssl_weight,
            "flip_ratio": args.flip_ratio,
            'gcn_layers': args.gcn_layers,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model, model_params, optimizer
