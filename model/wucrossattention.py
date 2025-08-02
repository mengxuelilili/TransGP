# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
# import numpy as np
# from sklearn.model_selection import KFold
# from Bio import SeqIO
# from sklearn.model_selection import train_test_split
# from torch.utils.data import Dataset, DataLoader, random_split, Subset
# from typing import Dict, Tuple, List
# import gpytorch
# from gpytorch.models import ApproximateGP
# from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
# from gpytorch.distributions import MultivariateNormal
# from gpytorch.kernels import ScaleKernel, RBFKernel
# from gpytorch.means import ConstantMean
# from gpytorch.mlls import VariationalELBO
# import os


# # 动态填充函数
# def dynamic_pad_collate(batch, max_lengths):
#     padded_batch = {
#         'light': [],
#         'heavy': [],
#         'antigen': [],
#         'label': []
#     }

#     for item in batch:
#         for key in ['light', 'heavy', 'antigen']:
#             seq = item[key]
#             padded = torch.zeros((max_lengths[key], seq.shape[-1]))
#             padded[:min(seq.shape[0], max_lengths[key])] = seq[:max_lengths[key]]
#             padded_batch[key].append(padded)
#         padded_batch['label'].append(item['label'])

#     return {
#         'light': torch.stack(padded_batch['light']),
#         'heavy': torch.stack(padded_batch['heavy']),
#         'antigen': torch.stack(padded_batch['antigen']),
#         'label': torch.tensor(padded_batch['label'], dtype=torch.float32)
#     }


# # 自定义数据集类
# class AbAgDataset(Dataset):
#     def __init__(self, data_path: str):
#         full_data = torch.load(data_path)
#         self.data = {
#             'light': full_data['light'],
#             'heavy': full_data['heavy'],
#             'antigen': full_data['antigen'],
#             'label': full_data['label']
#         }

#     def __len__(self) -> int:
#         return len(self.data['label'])

#     def __getitem__(self, idx: int) -> Dict:
#         return {
#             'light': self.data['light'][idx],
#             'heavy': self.data['heavy'][idx],
#             'antigen': self.data['antigen'][idx],
#             'label': self.data['label'][idx]
#         }
# def getCDRPos(_loop, cdr_scheme='chothia'):
#     # ASSUMES SEQUENCES ARE NUMBERED IN CHOTHIA SCHEME
#     if cdr_scheme == 'chothia':
#         CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
#                         '15', '16', '17', '18', '19', '20', '21', '22', '23'],
#                 'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F',
#                        '30G', '30H', '30I', '31', '32', '33', '34'],
#                 'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
#                         '48', '49'],
#                 'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#                 'L3F': ['57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72',
#                         '73', '74', '75',
#                         '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
#                 'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F',
#                        '95G', '95H', '95I', '95J', '96', '97'],
#                 'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

#                 'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
#                         '16', '17', '18', '19',
#                         '20', '21', '22', '23', '24', '25'],
#                 'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H',
#                        '31I', '31J', '32'],
#                 'H2F': ['33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51'],
#                 'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M',
#                        '52N', '52O', '53', '54', '55', '56'],
#                 'H3F': ['57', '58', '59', '59A', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68',
#                         '69', '70', '71', '72', '73', '74', '75', '76', '76A', '76B', '76C', '76D', '76E', '76F', '76G',
#                         '76H', '76I', '77', '78', '79', '80', '81', '82', '82A', '82B', '82C', '83',
#                         '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
#                 'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D',
#                        '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P',
#                        '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#                 'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
#     elif cdr_scheme == 'kabat':
#         CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
#                         '15', '16', '17', '18', '19', '20', '21', '22', '23'],
#                 'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D',
#                        '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
#                 'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
#                         '48', '49'],
#                 'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#                 'L3F': ['57', '58', '59', '60', '61',
#                         '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
#                         '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
#                 'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '96', '97'],
#                 'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

#                 'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
#                         '16', '17', '18', '19',
#                         '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30'],
#                 'H1': ['31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32', '33', '34',
#                        '35'],
#                 'H2F': ['36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49'],
#                 'H2': ['50', '51', '52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K',
#                        '52L',
#                        '52M', '52N', '52O', '53', '54', '55', '56', '57', '58', '59', '60', '60A', '61', '62', '63',
#                        '64', '64A', '65'],
#                 'H3F': ['66', '67', '68',
#                         '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '82A',
#                         '82B', '82C', '83',
#                         '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
#                 'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G',
#                        '100H',
#                        '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T',
#                        '100U',
#                        '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#                 'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
#     elif cdr_scheme == 'abm':
#         CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
#                         '15', '16', '17', '18', '19', '20', '21', '22', '23'],
#                 'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D',
#                        '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
#                 'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
#                         '48', '49'],
#                 'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#                 'L3F': ['57', '58', '59', '60', '61',
#                         '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
#                         '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
#                 'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '96', '97'],
#                 'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

#                 'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
#                         '16', '17', '18', '19',
#                         '20', '21', '22', '23', '24', '25'],
#                 'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H',
#                        '31I', '31J',
#                        '32', '33', '34', '35'],
#                 'H2F': ['36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49'],
#                 'H2': ['50', '51', '52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K',
#                        '52L',
#                        '52M', '52N', '52O', '53', '54', '55', '56', '57', '58'],
#                 'H3F': ['59', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68',
#                         '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '82A',
#                         '82B', '82C', '83',
#                         '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
#                 'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D',
#                        '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P',
#                        '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#                 'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
#     elif cdr_scheme == 'imgt':
#         ###THESE ARE IMGT CDRS IN IMGT NUMBERING
#         CDRS = {'L1F': ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
#                         '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26'],
#                 'L1': ['27', '28', '29', '30', '31', '32', '32A', '32B', '32C', '32D', '32E', '32F', '32G',
#                        '32H', '32I', '32J', '32K', '32L', '32M', '32N', '32O', '32P', '32Q', '32R', '32S',
#                        '32T', '32U', '32V', '32W', '32X', '32Y', '32Z', '33Z', '33Y', '33X', '33W', '33V',
#                        '33U', '33T', '33S', '33R', '33Q', '33P', '33O', '33N', '33M', '33L', '33K', '33J',
#                        '33I', '33H', '33G', '33F', '33E', '33D', '33C', '33B', '33A', '33', '34', '35', '36',
#                        '37', '38'],
#                 'L2F': ['39', '40', '41', '42', '43', '44', '45', '46', '47',
#                         '48', '49', '50', '51', '52', '53', '54', '55'],
#                 'L2': ['56', '57', '58', '59', '60', '60A', '60B', '60C', '60D', '60E', '60F', '60G', '60H',
#                        '60I', '60J', '60K', '60L', '60M', '60N', '60O', '60P', '60Q', '60R', '60S', '60T', '60U',
#                        '60V', '60W', '60X', '60Y', '60Z', '61Z', '61Y', '61X', '61W', '61V', '61U', '61T', '61S',
#                        '61R', '61Q', '61P', '61O', '61N', '61M', '61L', '61K', '61J', '61I', '61H', '61G', '61F',
#                        '61E', '61D', '61C', '61B', '61A', '61', '62', '63', '64', '65'],
#                 'L3F': ['66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
#                         '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88',
#                         '89', '90', '91', '92', '93', '94', '95', '96', '97', '98', '99', '100', '101', '102', '103',
#                         '104'],
#                 'L3': ['105', '106', '107', '108', '109', '110', '111', '111A', '111B', '111C', '111D', '111E',
#                        '111F', '111G', '111H', '111I', '111J', '111K', '111L', '111M', '111N', '111O', '111P', '111Q',
#                        '111R', '111S', '111T', '111U', '111V', '111W', '111X', '111Y', '111Z',
#                        '112Z', '112Y', '112X', '112W', '112V',
#                        '112U', '112T', '112S', '112R', '112Q', '112P', '112O', '112N',
#                        '112M', '112L', '112K', '112J', '112I', '112H', '112G', '112F', '112E', '112D', '112C', '112B',
#                        '112A', '112',
#                        '113', '114', '115', '116', '117'],
#                 'L4F': ['118', '119', '120', '121', '122', '123', '124', '125', '126', '127', '128', '129'],

#                 'H1F': ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
#                         '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26'],
#                 'H1': ['27', '28', '29', '30', '31', '32', '32A', '32B', '32C', '32D', '32E', '32F', '32G',
#                        '32H', '32I', '32J', '32K', '32L', '32M', '32N', '32O', '32P', '32Q', '32R', '32S',
#                        '32T', '32U', '32V', '32W', '32X', '32Y', '32Z', '33Z', '33Y', '33X', '33W', '33V',
#                        '33U', '33T', '33S', '33R', '33Q', '33P', '33O', '33N', '33M', '33L', '33K', '33J',
#                        '33I', '33H', '33G', '33F', '33E', '33D', '33C', '33B', '33A', '33', '34', '35', '36',
#                        '37', '38'],
#                 'H2F': ['39', '40', '41', '42', '43', '44', '45', '46', '47',
#                         '48', '49', '50', '51', '52', '53', '54', '55'],
#                 'H2': ['56', '57', '58', '59', '60', '60A', '60B', '60C', '60D', '60E', '60F', '60G', '60H',
#                        '60I', '60J', '60K', '60L', '60M', '60N', '60O', '60P', '60Q', '60R', '60S', '60T',
#                        '60U', '60V', '60W', '60X', '60Y', '60Z', '61Z', '61Y', '61X', '61W', '61V', '61U',
#                        '61T', '61S', '61R', '61Q', '61P', '61O', '61N', '61M', '61L', '61K', '61J', '61I',
#                        '61H', '61G', '61F', '61E', '61D', '61C', '61B', '61A', '61', '62', '63', '64', '65'],
#                 'H3F': ['66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
#                         '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88',
#                         '89', '90', '91', '92', '93', '94', '95', '96', '97', '98', '99', '100', '101', '102', '103',
#                         '104'],
#                 'H3': ['105', '106', '107', '108', '109', '110', '111', '111A', '111B', '111C', '111D', '111E',
#                        '111F', '111G', '111H', '111I', '111J', '111K', '111L', '111M', '111N', '111O', '111P', '111Q',
#                        '111R', '111S', '111T', '111U', '111V', '111W', '111X', '111Y', '111Z',
#                        '111AA', '111BB', '111CC', '111DD', '111EE', '111FF', '112FF', '112EE', '112DD', '112CC',
#                        '112BB', '112AA',
#                        '112Z', '112Y', '112X', '112W', '112V',
#                        '112U', '112T', '112S', '112R', '112Q', '112P', '112O', '112N',
#                        '112M', '112L', '112K', '112J', '112I', '112H', '112G', '112F', '112E', '112D', '112C', '112B',
#                        '112A', '112',
#                        '113', '114', '115', '116', '117'],
#                 'H4F': ['118', '119', '120', '121', '122', '123', '124', '125', '126', '127', '128', '129']}

#     elif cdr_scheme == 'north':
#         CDRS = {
#             'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17',
#                     '18', '19', '20', '21', '22', '23'],
#             'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H',
#                    '30I', '31', '32', '33', '34'],
#             'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48'],
#             'L2': ['49', '50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#             'L3F': ['57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72',
#                     '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
#             'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '95G', '95H',
#                    '95I', '95J', '96', '97'],
#             'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],
#             'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16',
#                     '17', '18', '19', '20', '21', '22'],
#             'H1': ['23', '24', '25', '26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F',
#                    '31G', '31H', '31I', '31J', '32', '33', '34', '35'],
#             'H2F': ['36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49'],
#             'H2': ['50', '51', '52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L',
#                    '52M', '52N', '52O', '53', '54', '55', '56', '57', '58'],
#             'H3F': ['59', '59A', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68', '69', '70', '71',
#                     '72', '73', '74', '75', '76', '76A', '76B', '76C', '76D', '76E', '76F', '76G', '76H', '76I', '77',
#                     '78', '79', '80', '81', '82', '82A', '82B', '82C', '83', '84', '85', '86', '87', '88', '89', '90',
#                     '91', '92'],
#             'H3': ['93', '94', '95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F',
#                    '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R',
#                    '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#             'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}

#     return CDRS[_loop]
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len = 2000):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype = torch.float).unsqueeze(1)
#         div_term = torch.exp(
#             torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe.unsqueeze(0))

#     def forward(self, x):
#         return x + self.pe[:, :x.size(1), :]


# class RoformerAttention(nn.Module):
#     def __init__(self, embed_dim, num_heads = 4, dropout_rate = 0.1, init_cdr_weight = 1.0):
#         super().__init__()
#         assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
#         self.num_heads = num_heads
#         self.head_dim = embed_dim // num_heads
#         self.embed_dim = embed_dim

#         self.query = nn.Linear(embed_dim, embed_dim)
#         self.key = nn.Linear(embed_dim, embed_dim)
#         self.value = nn.Linear(embed_dim, embed_dim)
#         self.out = nn.Linear(embed_dim, embed_dim)
#         self.dropout = nn.Dropout(dropout_rate)
#         self.cdr_weight = nn.Parameter(torch.tensor(init_cdr_weight), requires_grad = True)

#     def forward(self, x, cdr_mask = None):
#         batch_size, seq_len, _ = x.size()
#         Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

#         attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
#         if cdr_mask is not None:
#             attn_scores = attn_scores * (1 + cdr_mask * self.cdr_weight)
#         attn_weights = torch.softmax(attn_scores, dim = -1)
#         attn_output = torch.matmul(self.dropout(attn_weights), V)
#         attn_output = attn_output.transpose(1, 2).contiguous()
#         attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)
#         return self.out(attn_output)


# class GlobalAttention(nn.Module):
#     def __init__(self, antigen_embed_dim, hidden_dim = 500, num_heads = 2):
#         super().__init__()
#         self.fc_antigen = nn.Linear(antigen_embed_dim, hidden_dim)
#         self.position_enc = PositionalEncoding(hidden_dim)
#         self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads)
#         self.layer_norm = nn.LayerNorm(hidden_dim)

#     def forward(self, antigen_features):
#         # 添加输入形状检查
#         if antigen_features.dim() not in [2, 3]:
#             raise ValueError(f"Expected input dimension 2 or 3, got {antigen_features.dim()}")

#         # 展平处理以适应线性层
#         original_shape = antigen_features.shape
#         if antigen_features.dim() == 3:
#             batch_size, seq_len, feat_dim = original_shape
#             antigen_features = antigen_features.reshape(-1, feat_dim)

#         x = self.fc_antigen(antigen_features)

#         # 恢复序列结构
#         if len(original_shape) == 3:
#             x = x.reshape(batch_size, seq_len, -1)

#         x = self.position_enc(x)
#         x = x.permute(1, 0, 2)
#         attn_output, _ = self.self_attn(x, x, x)
#         attn_output = attn_output.permute(1, 0, 2)
#         attn_output = self.layer_norm(attn_output + x.permute(1, 0, 2))
#         return attn_output


# class MultimodalFusionLayer(nn.Module):
#     def __init__(self, input_dim_light, input_dim_heavy, input_dim_antigen, hidden_dim=500, num_heads=8):
#         super().__init__()
#         # 修改1：增加输入维度转换（因为不再使用交叉注意力）
#         self.fc_light = nn.Linear(input_dim_light, hidden_dim)
#         self.fc_heavy = nn.Linear(input_dim_heavy, hidden_dim)
#         self.fc_antigen = nn.Linear(input_dim_antigen, hidden_dim)
        
#         # 修改2：移除所有CrossAttention相关定义
#         self.pool = nn.AdaptiveMaxPool1d(1)
#         self.fc_fusion = nn.Linear(hidden_dim * 3, 256)  # 保持输出维度不变
#         self.layer_norm = nn.LayerNorm(256)

#     def forward(self, light_chain, heavy_chain, antigen):
#         # 修改3：直接拼接处理（替代交叉注意力）
#         light_chain = self.fc_light(light_chain)
#         heavy_chain = self.fc_heavy(heavy_chain)
#         antigen = self.fc_antigen(antigen)
        
#         # 修改4：简单拼接+池化（替代交叉注意力）
#         light_pooled = self.pool(light_chain.transpose(1, 2)).squeeze(-1)
#         heavy_pooled = self.pool(heavy_chain.transpose(1, 2)).squeeze(-1)
#         antigen_pooled = self.pool(antigen.transpose(1, 2)).squeeze(-1)
        
#         fused_features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=-1)
#         return self.layer_norm(self.fc_fusion(fused_features))


# class GPClassifier(ApproximateGP):
#     def __init__(self, input_dim = 256):
#         # 初始化inducing points
#         inducing_points = torch.randn(128, input_dim)

#         variational_distribution = CholeskyVariationalDistribution(
#             num_inducing_points = 128,
#             batch_shape = torch.Size([2]))

#         variational_strategy = VariationalStrategy(
#             self,
#             inducing_points = inducing_points,
#             variational_distribution = variational_distribution,
#             learn_inducing_locations = True)

#         super().__init__(variational_strategy)

#         self.mean_module = ConstantMean(batch_shape = torch.Size([2]))
#         self.covar_module = ScaleKernel(
#             RBFKernel(ard_num_dims = input_dim, batch_shape = torch.Size([2])),
#             batch_shape = torch.Size([2]))

#         # 分类头参数
#         self.output_weights = nn.Parameter(torch.randn(2, input_dim))
#         self.output_bias = nn.Parameter(torch.zeros(2))
#         self.input_dim = input_dim

#     def forward(self, x):
#         # 确保输入是二维的 [batch_size, features]
#         if x.dim() != 2:
#             x = x.view(-1, self.input_dim)

#         # 扩展维度用于变分策略 [2, batch_size, features]
#         x_expanded = x.unsqueeze(0).expand(2, -1, -1)

#         # 获取潜在分布
#         mean_x = self.mean_module(x_expanded)
#         covar_x = self.covar_module(x_expanded)
#         latent_pred = MultivariateNormal(mean_x, covar_x)

#         # 计算logits (单独计算，不包含在GP流程中)
#         logits = (x @ self.output_weights.t()) + self.output_bias  # [batch_size, 2]

#         # 只返回latent_pred，logits通过其他方式传递
#         return latent_pred

#     def predict(self, x):
#         """单独的方法用于获取logits"""
#         with torch.no_grad():
#             if x.dim() != 2:
#                 x = x.view(-1, self.input_dim)
#             return (x @ self.output_weights.t()) + self.output_bias


# class AntigenAntibodyAffinityModel(nn.Module):
#     def __init__(self, cdr_boundaries_light, cdr_boundaries_heavy, num_heads = 2,
#                  embed_dim = 532, antigen_embed_dim = 500, hidden_dim = 500):
#         super().__init__()
#         self.cdr_boundaries_light = cdr_boundaries_light
#         self.cdr_boundaries_heavy = cdr_boundaries_heavy
#         self.roformer_light = RoformerAttention(embed_dim, num_heads)
#         self.roformer_heavy = RoformerAttention(embed_dim, num_heads)
#         self.global_attention = GlobalAttention(antigen_embed_dim, hidden_dim, num_heads)
#         # 修改5：使用修改后的MultimodalFusionLayer
#         self.fusion = MultimodalFusionLayer(
#             input_dim_light=embed_dim,
#             input_dim_heavy=embed_dim,
#             input_dim_antigen=hidden_dim,  # 注意维度匹配
#             hidden_dim=hidden_dim)  
#         # 初始化GPClassifier，可以预先知道fusion输出是256维
#         self.gp_classifier = GPClassifier(input_dim = 256)
#         self.calibrator = nn.Sequential(
#             nn.Linear(1, 1),
#             nn.Sigmoid())

#     def create_cdr_mask(self, batch_size, num_heads, seq_length, cdr_boundaries, device):
#         mask = torch.zeros(seq_length, seq_length, dtype = torch.float32, device = device)
#         for cdr in cdr_boundaries:
#             for pos in cdr:
#                 if pos.isdigit():
#                     pos_index = int(pos)
#                     mask[pos_index, pos_index] = 1
#         mask = mask.unsqueeze(0).unsqueeze(0)
#         mask = mask.expand(batch_size, num_heads, seq_length, seq_length)
#         return mask

#     def forward(self, light, heavy, antigen):
#         if light.dim() == 4:
#             light = light.squeeze(1)
#         if heavy.dim() == 4:
#             heavy = heavy.squeeze(1)
#         if antigen.dim() == 4:
#             antigen = antigen.squeeze(1)

#         batch_size = heavy.size(0)
#         seq_length_heavy = heavy.size(1)
#         seq_length_light = light.size(1)

#         cdr_mask_heavy = self.create_cdr_mask(
#             batch_size,
#             self.roformer_heavy.num_heads,
#             seq_length_heavy,
#             self.cdr_boundaries_heavy,
#             heavy.device
#         )
#         cdr_mask_light = self.create_cdr_mask(
#             batch_size,
#             self.roformer_light.num_heads,
#             seq_length_light,
#             self.cdr_boundaries_light,
#             light.device
#         )

#         light_cdr = self.roformer_light(light, cdr_mask_light)
#         heavy_cdr = self.roformer_heavy(heavy, cdr_mask_heavy)
#         antigen_global = self.global_attention(antigen)
#         fused_features = self.fusion(light_cdr, heavy_cdr, antigen_global)

#         # 确保特征维度正确 [batch_size, 256]
#         if fused_features.dim() > 2:
#             fused_features = fused_features.mean(dim = 1)

#         # 获取潜在分布
#         latent_pred = self.gp_classifier(fused_features)

#         # 单独计算logits
#         logits = (fused_features @ self.gp_classifier.output_weights.t()) + self.gp_classifier.output_bias
#         logits = logits.t()

#         prob = self.calibrator(logits.mean(dim = 0).unsqueeze(-1))

#         return {
#             "prob": prob.squeeze(-1),
#             "latent": latent_pred,
#             "logits": logits
#         }

# class EnhancedModelTrainer:
#     def __init__(self, model, train_loader, val_loader, test_loader, params, device):
#         self.model = model.to(device)
#         self.train_loader = train_loader
#         self.val_loader = val_loader
#         self.test_loader = test_loader
#         self.device = device
        
#         # 确保likelihood也在正确设备上
#         self.likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)
#         self.mll = gpytorch.mlls.VariationalELBO(
#             self.likelihood,
#             model.gp_classifier,
#             num_data=len(train_loader.dataset))
        
#         # 优化器（关键修改：移除了cross attention相关参数）
#         self.gp_optimizer = torch.optim.Adam([
#             {'params': model.gp_classifier.parameters()},
#             {'params': model.calibrator.parameters()}
#         ], lr=params['gp_lr'])
        
#         self.feature_optimizer = torch.optim.AdamW([
#             {'params': model.roformer_light.parameters()},
#             {'params': model.roformer_heavy.parameters()},
#             {'params': model.global_attention.parameters()},
#             {'params': model.fusion.parameters()}  # 仅保留fusion的线性层参数
#         ], lr=params['feature_lr'])
        
#         self.best_recall = 0.0
#         self.best_model_path = "best_model_no_cross_attn.pth"  # 修改保存文件名

#     def train_epoch(self):
#         self.model.train()
#         self.likelihood.train()  # 确保likelihood在训练模式
#         total_loss = 0
        
#         for batch in self.train_loader:
#             # 确保所有数据都在正确设备上
#             inputs = {
#                 'light': batch['light'].to(self.device),
#                 'heavy': batch['heavy'].to(self.device),
#                 'antigen': batch['antigen'].to(self.device)
#             }
#             targets = batch['label'].float().to(self.device)
            
#             self.feature_optimizer.zero_grad()
#             self.gp_optimizer.zero_grad()
            
#             outputs = self.model(**inputs)
            
#             # 确保计算在相同设备上
#             gp_loss = -self.mll(outputs["latent"], targets).mean()  # 取均值
#             bce_loss = torch.nn.functional.binary_cross_entropy(outputs["prob"], targets)
            
#             loss = gp_loss + bce_loss  # 确保 loss 是标量
            
#             loss.backward()
#             self.feature_optimizer.step()
#             self.gp_optimizer.step()
            
#             total_loss += loss.item()
        
#         return total_loss / len(self.train_loader)

#     def evaluate(self, loader):
#         self.model.eval()
#         self.likelihood.eval()  # 确保likelihood在评估模式
#         probs, targets = [], []
        
#         with torch.no_grad(), gpytorch.settings.fast_pred_var():
#             for batch in loader:
#                 inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
#                 targets_batch = batch['label'].float().to(self.device)
#                 targets.append(targets_batch.cpu())  # 只在最后转移到CPU
                
#                 outputs = self.model(**inputs)
#                 probs.append(outputs["prob"].cpu())  # 只在最后转移到CPU
        
#         probs = torch.cat(probs)
#         targets = torch.cat(targets)
        
#         # 计算指标
#         auroc = roc_auc_score(targets.numpy(), probs.numpy())
#         acc = accuracy_score(targets.numpy(), (probs > 0.7).numpy())
#         precision = precision_score(targets.numpy(), (probs > 0.7).numpy())
#         recall = recall_score(targets.numpy(), (probs > 0.7).numpy())
#         f1 = f1_score(targets.numpy(), (probs > 0.7).numpy())
#         ece = self.compute_ece(probs, targets)  # 计算ECE指标
        
#         return {
#             'AUROC': auroc,
#             'Accuracy': acc,
#             'Precision': precision,
#             'Recall': recall,
#             'F1': f1,
#             'ECE': ece  # 添加ECE指标
#         }

#     def compute_ece(self, probs, labels, n_bins=15):
#         """
#         计算Expected Calibration Error (ECE)
#         """
#         # 确保计算在相同设备上
#         probs = probs.to(self.device)
#         labels = labels.to(self.device)
        
#         bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=self.device)
#         bin_lowers = bin_boundaries[:-1]
#         bin_uppers = bin_boundaries[1:]

#         ece = torch.zeros(1, device=self.device)
#         for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
#             in_bin = (probs > bin_lower) * (probs <= bin_upper)
#             prop_in_bin = in_bin.float().mean()
            
#             if prop_in_bin.item() > 0:
#                 accuracy_in_bin = labels[in_bin].float().mean()
#                 avg_confidence_in_bin = probs[in_bin].mean()
#                 ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
#         return ece.item()

#     def train(self, epochs, fold):
#         best_score = 0.0
#         best_model_path = f"{fold}_model_no_cross_attn.pth"  # 修改fold文件名

#         for epoch in range(epochs):
#             train_loss = self.train_epoch()
#             val_metrics = self.evaluate(self.val_loader)

#             print(f"\nEpoch {epoch + 1}/{epochs} (w/o CrossAttention)")
#             print(f"Train Loss: {train_loss:.4f}")
#             print("Validation Metrics:")
#             for name, value in val_metrics.items():
#                 print(f"{name}: {value:.4f}")

#             if val_metrics['AUROC'] > best_score and val_metrics['F1'] > best_score:
#                 best_score = min(val_metrics['AUROC'], val_metrics['F1'])
#                 torch.save(self.model.state_dict(), best_model_path)
#                 print(f"Saved new best model (w/o CrossAttention) for fold {fold}")
#         self.model.load_state_dict(torch.load(best_model_path))
#         print(f"Loaded best model for fold {fold} with AUROC: {val_metrics['AUROC']:.4f}, F1: {val_metrics['F1']:.4f}")

#         val_metrics = self.evaluate(self.val_loader)
#         print("\n=== Best Model Validation Metrics ===")
#         for name, value in val_metrics.items():
#             print(f"{name}: {value:.4f}")

#         test_metrics = self.evaluate(self.test_loader)
#         print("\n=== Best Model Test Metrics ===")
#         for name, value in test_metrics.items():
#             print(f"{name}: {value:.4f}")

#         return best_model_path


# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     DATA_PATH = "/tmp/AbAg/data/train2_xin.pt"

#     full_dataset = AbAgDataset(DATA_PATH)

#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#     fold_metrics = []
#     best_model_paths = []
#     all_fold_metrics = []  # 用于保存每个 fold 的验证指标

#     for fold, (train_indices, val_indices) in enumerate(kf.split(full_dataset)):
#         print(f"\n=== Fold {fold + 1}/5 (w/o CrossAttention) ===")  # 添加实验标识

#         train_dataset = Subset(full_dataset, train_indices)
#         val_dataset = Subset(full_dataset, val_indices)

#         max_lengths = {
#             'light': full_dataset.data['light'].shape[1],
#             'heavy': full_dataset.data['heavy'].shape[1],
#             'antigen': full_dataset.data['antigen'].shape[1]
#         }

#         def collate_fn(batch):
#             return dynamic_pad_collate(batch, max_lengths)

#         train_loader = DataLoader(
#             train_dataset,
#             batch_size=32,
#             shuffle=True,
#             collate_fn=collate_fn
#         )
#         val_loader = DataLoader(
#             val_dataset,
#             batch_size=32,
#             collate_fn=collate_fn
#         )

#         cdr_boundaries_heavy = [
#             getCDRPos('H1', cdr_scheme='chothia'),
#             getCDRPos('H2', cdr_scheme='chothia'),
#             getCDRPos('H3', cdr_scheme='chothia')
#         ]

#         cdr_boundaries_light = [
#             getCDRPos('L1', cdr_scheme='chothia'),
#             getCDRPos('L2', cdr_scheme='chothia'),
#             getCDRPos('L3', cdr_scheme='chothia')
#         ]

#         model = AntigenAntibodyAffinityModel(
#             cdr_boundaries_light,
#             cdr_boundaries_heavy,
#             embed_dim=532,
#             antigen_embed_dim=500
#         ).to(device)

#         trainer = EnhancedModelTrainer(
#             model=model,
#             train_loader=train_loader,
#             val_loader=val_loader,
#             test_loader=val_loader,
#             params={
#                 "gp_lr": 1e-3,
#                 "feature_lr": 1e-5
#             },
#             device=device
#         )

#         best_model_path = trainer.train(epochs=50, fold=fold + 1)
#         best_model_paths.append(best_model_path)

#         val_metrics = trainer.evaluate(val_loader)
#         fold_metrics.append(val_metrics)
#         all_fold_metrics.append(val_metrics)  # 保存每个 fold 的验证指标
#         print(f"\n=== Fold {fold + 1} newValidation Metrics ===")
#         for name, value in val_metrics.items():
#             print(f"{name}: {value:.4f}")

#     # 计算每个模型在所有 fold 上的平均指标
#     avg_auroc = [sum([metrics['AUROC'] for metrics in all_fold_metrics]) / len(all_fold_metrics)]
#     avg_f1 = [sum([metrics['F1'] for metrics in all_fold_metrics]) / len(all_fold_metrics)]

#     best_composite_score = 0.0
#     best_model_path = ""
#     for path in best_model_paths:
#         model.load_state_dict(torch.load(path))
#         metrics = trainer.evaluate(val_loader)
#         current_score = min(metrics['AUROC'], metrics['F1'])
#         if current_score > best_composite_score:
#             best_composite_score = current_score
#             best_model_path = path

#     os.rename(best_model_path, "model_no_cross_attn.pth")
#     print(f"Saved best model (w/o CrossAttention) with AUROC: {metrics['AUROC']:.4f}, F1: {metrics['F1']:.4f}")


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
from sklearn.model_selection import KFold
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from typing import Dict, Tuple, List
import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.means import ConstantMean
from gpytorch.mlls import VariationalELBO
import os


# 动态填充函数
def dynamic_pad_collate(batch, max_lengths):
    padded_batch = {
        'light': [],
        'heavy': [],
        'antigen': [],
        'label': []
    }

    for item in batch:
        for key in ['light', 'heavy', 'antigen']:
            seq = item[key]
            padded = torch.zeros((max_lengths[key], seq.shape[-1]))
            padded[:min(seq.shape[0], max_lengths[key])] = seq[:max_lengths[key]]
            padded_batch[key].append(padded)
        padded_batch['label'].append(item['label'])

    return {
        'light': torch.stack(padded_batch['light']),
        'heavy': torch.stack(padded_batch['heavy']),
        'antigen': torch.stack(padded_batch['antigen']),
        'label': torch.tensor(padded_batch['label'], dtype=torch.float32)
    }


# 自定义数据集类
class AbAgDataset(Dataset):
    def __init__(self, data_path: str):
        full_data = torch.load(data_path)
        self.data = {
            'light': full_data['light'],
            'heavy': full_data['heavy'],
            'antigen': full_data['antigen'],
            'label': full_data['label']
        }

    def __len__(self) -> int:
        return len(self.data['label'])

    def __getitem__(self, idx: int) -> Dict:
        return {
            'light': self.data['light'][idx],
            'heavy': self.data['heavy'][idx],
            'antigen': self.data['antigen'][idx],
            'label': self.data['label'][idx]
        }

def getCDRPos(_loop, cdr_scheme='chothia'):
    # ASSUMES SEQUENCES ARE NUMBERED IN CHOTHIA SCHEME
    if cdr_scheme == 'chothia':
        CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
                        '15', '16', '17', '18', '19', '20', '21', '22', '23'],
                'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F',
                       '30G', '30H', '30I', '31', '32', '33', '34'],
                'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
                        '48', '49'],
                'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
                'L3F': ['57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72',
                        '73', '74', '75',
                        '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
                'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F',
                       '95G', '95H', '95I', '95J', '96', '97'],
                'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

                'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
                        '16', '17', '18', '19',
                        '20', '21', '22', '23', '24', '25'],
                'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H',
                       '31I', '31J', '32'],
                'H2F': ['33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51'],
                'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M',
                       '52N', '52O', '53', '54', '55', '56'],
                'H3F': ['57', '58', '59', '59A', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68',
                        '69', '70', '71', '72', '73', '74', '75', '76', '76A', '76B', '76C', '76D', '76E', '76F', '76G',
                        '76H', '76I', '77', '78', '79', '80', '81', '82', '82A', '82B', '82C', '83',
                        '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
                'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D',
                       '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P',
                       '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
                'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
    elif cdr_scheme == 'kabat':
        CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
                        '15', '16', '17', '18', '19', '20', '21', '22', '23'],
                'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D',
                       '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
                'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
                        '48', '49'],
                'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
                'L3F': ['57', '58', '59', '60', '61',
                        '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
                        '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
                'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '96', '97'],
                'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

                'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
                        '16', '17', '18', '19',
                        '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30'],
                'H1': ['31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32', '33', '34',
                       '35'],
                'H2F': ['36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49'],
                'H2': ['50', '51', '52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K',
                       '52L',
                       '52M', '52N', '52O', '53', '54', '55', '56', '57', '58', '59', '60', '60A', '61', '62', '63',
                       '64', '64A', '65'],
                'H3F': ['66', '67', '68',
                        '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '82A',
                        '82B', '82C', '83',
                        '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
                'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G',
                       '100H',
                       '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T',
                       '100U',
                       '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
                'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
    elif cdr_scheme == 'abm':
        CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
                        '15', '16', '17', '18', '19', '20', '21', '22', '23'],
                'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D',
                       '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
                'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
                        '48', '49'],
                'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
                'L3F': ['57', '58', '59', '60', '61',
                        '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
                        '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
                'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '96', '97'],
                'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

                'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
                        '16', '17', '18', '19',
                        '20', '21', '22', '23', '24', '25'],
                'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H',
                       '31I', '31J',
                       '32', '33', '34', '35'],
                'H2F': ['36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49'],
                'H2': ['50', '51', '52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K',
                       '52L',
                       '52M', '52N', '52O', '53', '54', '55', '56', '57', '58'],
                'H3F': ['59', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68',
                        '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '82A',
                        '82B', '82C', '83',
                        '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
                'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D',
                       '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P',
                       '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
                'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
    elif cdr_scheme == 'imgt':
        ###THESE ARE IMGT CDRS IN IMGT NUMBERING
        CDRS = {'L1F': ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
                        '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26'],
                'L1': ['27', '28', '29', '30', '31', '32', '32A', '32B', '32C', '32D', '32E', '32F', '32G',
                       '32H', '32I', '32J', '32K', '32L', '32M', '32N', '32O', '32P', '32Q', '32R', '32S',
                       '32T', '32U', '32V', '32W', '32X', '32Y', '32Z', '33Z', '33Y', '33X', '33W', '33V',
                       '33U', '33T', '33S', '33R', '33Q', '33P', '33O', '33N', '33M', '33L', '33K', '33J',
                       '33I', '33H', '33G', '33F', '33E', '33D', '33C', '33B', '33A', '33', '34', '35', '36',
                       '37', '38'],
                'L2F': ['39', '40', '41', '42', '43', '44', '45', '46', '47',
                        '48', '49', '50', '51', '52', '53', '54', '55'],
                'L2': ['56', '57', '58', '59', '60', '60A', '60B', '60C', '60D', '60E', '60F', '60G', '60H',
                       '60I', '60J', '60K', '60L', '60M', '60N', '60O', '60P', '60Q', '60R', '60S', '60T', '60U',
                       '60V', '60W', '60X', '60Y', '60Z', '61Z', '61Y', '61X', '61W', '61V', '61U', '61T', '61S',
                       '61R', '61Q', '61P', '61O', '61N', '61M', '61L', '61K', '61J', '61I', '61H', '61G', '61F',
                       '61E', '61D', '61C', '61B', '61A', '61', '62', '63', '64', '65'],
                'L3F': ['66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
                        '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88',
                        '89', '90', '91', '92', '93', '94', '95', '96', '97', '98', '99', '100', '101', '102', '103',
                        '104'],
                'L3': ['105', '106', '107', '108', '109', '110', '111', '111A', '111B', '111C', '111D', '111E',
                       '111F', '111G', '111H', '111I', '111J', '111K', '111L', '111M', '111N', '111O', '111P', '111Q',
                       '111R', '111S', '111T', '111U', '111V', '111W', '111X', '111Y', '111Z',
                       '112Z', '112Y', '112X', '112W', '112V',
                       '112U', '112T', '112S', '112R', '112Q', '112P', '112O', '112N',
                       '112M', '112L', '112K', '112J', '112I', '112H', '112G', '112F', '112E', '112D', '112C', '112B',
                       '112A', '112',
                       '113', '114', '115', '116', '117'],
                'L4F': ['118', '119', '120', '121', '122', '123', '124', '125', '126', '127', '128', '129'],

                'H1F': ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
                        '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26'],
                'H1': ['27', '28', '29', '30', '31', '32', '32A', '32B', '32C', '32D', '32E', '32F', '32G',
                       '32H', '32I', '32J', '32K', '32L', '32M', '32N', '32O', '32P', '32Q', '32R', '32S',
                       '32T', '32U', '32V', '32W', '32X', '32Y', '32Z', '33Z', '33Y', '33X', '33W', '33V',
                       '33U', '33T', '33S', '33R', '33Q', '33P', '33O', '33N', '33M', '33L', '33K', '33J',
                       '33I', '33H', '33G', '33F', '33E', '33D', '33C', '33B', '33A', '33', '34', '35', '36',
                       '37', '38'],
                'H2F': ['39', '40', '41', '42', '43', '44', '45', '46', '47',
                        '48', '49', '50', '51', '52', '53', '54', '55'],
                'H2': ['56', '57', '58', '59', '60', '60A', '60B', '60C', '60D', '60E', '60F', '60G', '60H',
                       '60I', '60J', '60K', '60L', '60M', '60N', '60O', '60P', '60Q', '60R', '60S', '60T',
                       '60U', '60V', '60W', '60X', '60Y', '60Z', '61Z', '61Y', '61X', '61W', '61V', '61U',
                       '61T', '61S', '61R', '61Q', '61P', '61O', '61N', '61M', '61L', '61K', '61J', '61I',
                       '61H', '61G', '61F', '61E', '61D', '61C', '61B', '61A', '61', '62', '63', '64', '65'],
                'H3F': ['66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
                        '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88',
                        '89', '90', '91', '92', '93', '94', '95', '96', '97', '98', '99', '100', '101', '102', '103',
                        '104'],
                'H3': ['105', '106', '107', '108', '109', '110', '111', '111A', '111B', '111C', '111D', '111E',
                       '111F', '111G', '111H', '111I', '111J', '111K', '111L', '111M', '111N', '111O', '111P', '111Q',
                       '111R', '111S', '111T', '111U', '111V', '111W', '111X', '111Y', '111Z',
                       '111AA', '111BB', '111CC', '111DD', '111EE', '111FF', '112FF', '112EE', '112DD', '112CC',
                       '112BB', '112AA',
                       '112Z', '112Y', '112X', '112W', '112V',
                       '112U', '112T', '112S', '112R', '112Q', '112P', '112O', '112N',
                       '112M', '112L', '112K', '112J', '112I', '112H', '112G', '112F', '112E', '112D', '112C', '112B',
                       '112A', '112',
                       '113', '114', '115', '116', '117'],
                'H4F': ['118', '119', '120', '121', '122', '123', '124', '125', '126', '127', '128', '129']}

    elif cdr_scheme == 'north':
        CDRS = {
            'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17',
                    '18', '19', '20', '21', '22', '23'],
            'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H',
                   '30I', '31', '32', '33', '34'],
            'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48'],
            'L2': ['49', '50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
            'L3F': ['57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72',
                    '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
            'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '95G', '95H',
                   '95I', '95J', '96', '97'],
            'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],
            'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16',
                    '17', '18', '19', '20', '21', '22'],
            'H1': ['23', '24', '25', '26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F',
                   '31G', '31H', '31I', '31J', '32', '33', '34', '35'],
            'H2F': ['36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49'],
            'H2': ['50', '51', '52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L',
                   '52M', '52N', '52O', '53', '54', '55', '56', '57', '58'],
            'H3F': ['59', '59A', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68', '69', '70', '71',
                    '72', '73', '74', '75', '76', '76A', '76B', '76C', '76D', '76E', '76F', '76G', '76H', '76I', '77',
                    '78', '79', '80', '81', '82', '82A', '82B', '82C', '83', '84', '85', '86', '87', '88', '89', '90',
                    '91', '92'],
            'H3': ['93', '94', '95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F',
                   '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R',
                   '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
            'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}

    return CDRS[_loop]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class RoformerAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1, init_cdr_weight=1.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.cdr_weight = nn.Parameter(torch.tensor(init_cdr_weight), requires_grad=True)

    def forward(self, x, cdr_mask=None):
        batch_size, seq_len, _ = x.size()
        
        # Project inputs to query, key, value
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        
        # Apply CDR mask if provided
        if cdr_mask is not None:
            attn_scores = attn_scores * (1 + cdr_mask * self.cdr_weight)
            
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(self.dropout(attn_weights), V)
        
        # Combine heads and project back to original dimension
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)
        return self.out(attn_output)


class GlobalAttention(nn.Module):
    def __init__(self, antigen_embed_dim, hidden_dim=500, num_heads=2):
        super().__init__()
        self.fc_antigen = nn.Linear(antigen_embed_dim, hidden_dim)
        self.position_enc = PositionalEncoding(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, antigen_features):
        # 添加输入形状检查
        if antigen_features.dim() not in [2, 3]:
            raise ValueError(f"Expected input dimension 2 or 3, got {antigen_features.dim()}")

        # 展平处理以适应线性层
        original_shape = antigen_features.shape
        if antigen_features.dim() == 3:
            batch_size, seq_len, feat_dim = original_shape
            antigen_features = antigen_features.reshape(-1, feat_dim)

        x = self.fc_antigen(antigen_features)

        # 恢复序列结构
        if len(original_shape) == 3:
            x = x.reshape(batch_size, seq_len, -1)

        x = self.position_enc(x)
        x = x.permute(1, 0, 2)  # [seq_len, batch_size, hidden_dim]
        attn_output, _ = self.self_attn(x, x, x)
        attn_output = attn_output.permute(1, 0, 2)  # [batch_size, seq_len, hidden_dim]
        attn_output = self.layer_norm(attn_output + x.permute(1, 0, 2))
        return attn_output


class MultimodalFusionLayer(nn.Module):
    def __init__(self, input_dim_light, input_dim_heavy, input_dim_antigen, hidden_dim=500):
        super().__init__()
        self.fc_light = nn.Linear(input_dim_light, hidden_dim)
        self.fc_heavy = nn.Linear(input_dim_heavy, hidden_dim)
        self.fc_antigen = nn.Linear(input_dim_antigen, hidden_dim)
        
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc_fusion = nn.Linear(hidden_dim * 3, 256)
        self.layer_norm = nn.LayerNorm(256)

    def forward(self, light_chain, heavy_chain, antigen):
        light_chain = self.fc_light(light_chain)
        heavy_chain = self.fc_heavy(heavy_chain)
        antigen = self.fc_antigen(antigen)
        
        light_pooled = self.pool(light_chain.transpose(1, 2)).squeeze(-1)
        heavy_pooled = self.pool(heavy_chain.transpose(1, 2)).squeeze(-1)
        antigen_pooled = self.pool(antigen.transpose(1, 2)).squeeze(-1)
        
        fused_features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=-1)
        return self.layer_norm(self.fc_fusion(fused_features))


class GPClassifier(ApproximateGP):
    def __init__(self, input_dim=256):
        # 初始化inducing points
        inducing_points = torch.randn(128, input_dim)

        variational_distribution = CholeskyVariationalDistribution(
            num_inducing_points=128,
            batch_shape=torch.Size([2]))

        variational_strategy = VariationalStrategy(
            self,
            inducing_points=inducing_points,
            variational_distribution=variational_distribution,
            learn_inducing_locations=True)

        super().__init__(variational_strategy)

        self.mean_module = ConstantMean(batch_shape=torch.Size([2]))
        self.covar_module = ScaleKernel(
            RBFKernel(ard_num_dims=input_dim, batch_shape=torch.Size([2])),
            batch_shape=torch.Size([2]))

        # 分类头参数
        self.output_weights = nn.Parameter(torch.randn(2, input_dim))
        self.output_bias = nn.Parameter(torch.zeros(2))
        self.input_dim = input_dim

    def forward(self, x):
        # 确保输入是二维的 [batch_size, features]
        if x.dim() != 2:
            x = x.view(-1, self.input_dim)

        # 扩展维度用于变分策略 [2, batch_size, features]
        x_expanded = x.unsqueeze(0).expand(2, -1, -1)

        # 获取潜在分布
        mean_x = self.mean_module(x_expanded)
        covar_x = self.covar_module(x_expanded)
        latent_pred = MultivariateNormal(mean_x, covar_x)

        # 计算logits (单独计算，不包含在GP流程中)
        logits = (x @ self.output_weights.t()) + self.output_bias  # [batch_size, 2]

        # 只返回latent_pred，logits通过其他方式传递
        return latent_pred

    def predict(self, x):
        """单独的方法用于获取logits"""
        with torch.no_grad():
            if x.dim() != 2:
                x = x.view(-1, self.input_dim)
            return (x @ self.output_weights.t()) + self.output_bias


class AntigenAntibodyAffinityModel(nn.Module):
    def __init__(self, cdr_boundaries_light, cdr_boundaries_heavy, num_heads=2,
                 embed_dim=60, antigen_embed_dim=60, hidden_dim=500):
        super().__init__()
        self.cdr_boundaries_light = cdr_boundaries_light
        self.cdr_boundaries_heavy = cdr_boundaries_heavy
        self.roformer_light = RoformerAttention(embed_dim, num_heads)
        self.roformer_heavy = RoformerAttention(embed_dim, num_heads)
        self.global_attention = GlobalAttention(antigen_embed_dim, hidden_dim, num_heads)
        self.fusion = MultimodalFusionLayer(
            input_dim_light=embed_dim,
            input_dim_heavy=embed_dim,
            input_dim_antigen=hidden_dim,
            hidden_dim=hidden_dim)
        self.gp_classifier = GPClassifier(input_dim=256)
        self.calibrator = nn.Sequential(
            nn.Linear(1, 1),
            nn.Sigmoid())

    def create_cdr_mask(self, batch_size, num_heads, seq_length, cdr_boundaries, device):
        mask = torch.zeros(seq_length, seq_length, dtype=torch.float32, device=device)
        for cdr in cdr_boundaries:
            for pos in cdr:
                if pos.isdigit():
                    pos_index = int(pos)
                    if pos_index < seq_length:  # 确保索引不越界
                        mask[pos_index, pos_index] = 1
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = mask.expand(batch_size, num_heads, seq_length, seq_length)
        return mask

    def forward(self, light, heavy, antigen):
        # 检查输入维度并调整
        if light.dim() == 4:
            light = light.squeeze(1)
        if heavy.dim() == 4:
            heavy = heavy.squeeze(1)
        if antigen.dim() == 4:
            antigen = antigen.squeeze(1)

        batch_size = heavy.size(0)
        seq_length_heavy = heavy.size(1)
        seq_length_light = light.size(1)

        # 创建CDR masks
        cdr_mask_heavy = self.create_cdr_mask(
            batch_size,
            self.roformer_heavy.num_heads,
            seq_length_heavy,
            self.cdr_boundaries_heavy,
            heavy.device
        )
        cdr_mask_light = self.create_cdr_mask(
            batch_size,
            self.roformer_light.num_heads,
            seq_length_light,
            self.cdr_boundaries_light,
            light.device
        )

        # 处理各链
        light_cdr = self.roformer_light(light, cdr_mask_light)
        heavy_cdr = self.roformer_heavy(heavy, cdr_mask_heavy)
        antigen_global = self.global_attention(antigen)
        
        # 融合特征
        fused_features = self.fusion(light_cdr, heavy_cdr, antigen_global)

        # 确保特征维度正确 [batch_size, 256]
        if fused_features.dim() > 2:
            fused_features = fused_features.mean(dim=1)

        # 获取潜在分布
        latent_pred = self.gp_classifier(fused_features)

        # 单独计算logits
        logits = (fused_features @ self.gp_classifier.output_weights.t()) + self.gp_classifier.output_bias
        logits = logits.t()

        prob = self.calibrator(logits.mean(dim=0).unsqueeze(-1))

        return {
            "prob": prob.squeeze(-1),
            "latent": latent_pred,
            "logits": logits
        }


class EnhancedModelTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader, params, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # 确保likelihood也在正确设备上
        self.likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)
        self.mll = gpytorch.mlls.VariationalELBO(
            self.likelihood,
            model.gp_classifier,
            num_data=len(train_loader.dataset))
        
        # 优化器
        self.gp_optimizer = torch.optim.Adam([
            {'params': model.gp_classifier.parameters()},
            {'params': model.calibrator.parameters()}
        ], lr=params['gp_lr'])
        
        self.feature_optimizer = torch.optim.AdamW([
            {'params': model.roformer_light.parameters()},
            {'params': model.roformer_heavy.parameters()},
            {'params': model.global_attention.parameters()},
            {'params': model.fusion.parameters()}
        ], lr=params['feature_lr'])
        
        self.best_recall = 0.0
        self.best_model_path = "best_modelwu.pth"

    def train_epoch(self):
        self.model.train()
        self.likelihood.train()
        total_loss = 0
        
        for batch in self.train_loader:
            # 确保所有数据都在正确设备上
            inputs = {
                'light': batch['light'].to(self.device),
                'heavy': batch['heavy'].to(self.device),
                'antigen': batch['antigen'].to(self.device)
            }
            targets = batch['label'].float().to(self.device)
            
            self.feature_optimizer.zero_grad()
            self.gp_optimizer.zero_grad()
            
            outputs = self.model(**inputs)
            
            # 确保计算在相同设备上
            gp_loss = -self.mll(outputs["latent"], targets).mean()
            bce_loss = F.binary_cross_entropy(outputs["prob"], targets)
            
            loss = gp_loss + bce_loss
            
            loss.backward()
            self.feature_optimizer.step()
            self.gp_optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)

    def evaluate(self, loader):
        self.model.eval()
        self.likelihood.eval()
        probs, targets = [], []
        
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for batch in loader:
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                targets_batch = batch['label'].float().to(self.device)
                targets.append(targets_batch.cpu())
                
                outputs = self.model(**inputs)
                probs.append(outputs["prob"].cpu())
        
        probs = torch.cat(probs)
        targets = torch.cat(targets)
        
        # 计算指标
        auroc = roc_auc_score(targets.numpy(), probs.numpy())
        acc = accuracy_score(targets.numpy(), (probs > 0.7).numpy())
        precision = precision_score(targets.numpy(), (probs > 0.7).numpy())
        recall = recall_score(targets.numpy(), (probs > 0.7).numpy())
        f1 = f1_score(targets.numpy(), (probs > 0.7).numpy())
        ece = self.compute_ece(probs, targets)
        
        return {
            'AUROC': auroc,
            'Accuracy': acc,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'ECE': ece
        }

    def compute_ece(self, probs, labels, n_bins=15):
        """
        计算Expected Calibration Error (ECE)
        """
        probs = probs.to(self.device)
        labels = labels.to(self.device)
        
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=self.device)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = torch.zeros(1, device=self.device)
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs > bin_lower) * (probs <= bin_upper)
            prop_in_bin = in_bin.float().mean()
            
            if prop_in_bin.item() > 0:
                accuracy_in_bin = labels[in_bin].float().mean()
                avg_confidence_in_bin = probs[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
        return ece.item()

    def train(self, epochs, fold):
        best_score = 0.0
        best_model_path = f"{fold}_modelwu.pth"

        for epoch in range(epochs):
            train_loss = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)

            print(f"\nEpoch {epoch + 1}/{epochs} (w/o CrossAttention)")
            print(f"Train Loss: {train_loss:.4f}")
            print("Validation Metrics:")
            for name, value in val_metrics.items():
                print(f"{name}: {value:.4f}")

            if val_metrics['AUROC'] > best_score and val_metrics['F1'] > best_score:
                best_score = min(val_metrics['AUROC'], val_metrics['F1'])
                torch.save(self.model.state_dict(), best_model_path)
                print(f"Saved new best model (w/o CrossAttention) for fold {fold}")
        
        # Load best model for evaluation
        self.model.load_state_dict(torch.load(best_model_path))
        print(f"Loaded best model for fold {fold} with AUROC: {val_metrics['AUROC']:.4f}, F1: {val_metrics['F1']:.4f}")

        val_metrics = self.evaluate(self.val_loader)
        print("\n=== Best Model Validation Metrics ===")
        for name, value in val_metrics.items():
            print(f"{name}: {value:.4f}")

        test_metrics = self.evaluate(self.test_loader)
        print("\n=== Best Model Test Metrics ===")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        return best_model_path


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_PATH = "/tmp/AbAg/data/train3_xin.pt"

    full_dataset = AbAgDataset(DATA_PATH)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    best_model_paths = []
    all_fold_metrics = []

    for fold, (train_indices, val_indices) in enumerate(kf.split(full_dataset)):
        print(f"\n=== Fold {fold + 1}/5 ===")

        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)

        # 获取数据维度信息
        sample = full_dataset[0]
        embed_dim = sample['light'].shape[-1]  # 动态获取embedding维度
        antigen_embed_dim = sample['antigen'].shape[-1]

        max_lengths = {
            'light': full_dataset.data['light'].shape[1],
            'heavy': full_dataset.data['heavy'].shape[1],
            'antigen': full_dataset.data['antigen'].shape[1]
        }

        def collate_fn(batch):
            return dynamic_pad_collate(batch, max_lengths)

        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=32,
            collate_fn=collate_fn
        )

        cdr_boundaries_heavy = [
            getCDRPos('H1', cdr_scheme='chothia'),
            getCDRPos('H2', cdr_scheme='chothia'),
            getCDRPos('H3', cdr_scheme='chothia')
        ]

        cdr_boundaries_light = [
            getCDRPos('L1', cdr_scheme='chothia'),
            getCDRPos('L2', cdr_scheme='chothia'),
            getCDRPos('L3', cdr_scheme='chothia')
        ]

        model = AntigenAntibodyAffinityModel(
            cdr_boundaries_light=cdr_boundaries_light,
            cdr_boundaries_heavy=cdr_boundaries_heavy,
            embed_dim=embed_dim,  # 使用动态获取的维度
            antigen_embed_dim=antigen_embed_dim
        ).to(device)

        trainer = EnhancedModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=val_loader,
            params={
                "gp_lr": 1e-3,
                "feature_lr": 1e-5
            },
            device=device
        )

        best_model_path = trainer.train(epochs=50, fold=fold + 1)
        best_model_paths.append(best_model_path)

        val_metrics = trainer.evaluate(val_loader)
        fold_metrics.append(val_metrics)
        all_fold_metrics.append(val_metrics)
        print(f"\n=== Fold {fold + 1} Validation Metrics ===")
        for name, value in val_metrics.items():
            print(f"{name}: {value:.4f}")

    # 选择最佳模型
    best_composite_score = 0.0
    best_model_path = ""
    for path in best_model_paths:
        model.load_state_dict(torch.load(path))
        metrics = trainer.evaluate(val_loader)
        current_score = min(metrics['AUROC'], metrics['F1'])
        if current_score > best_composite_score:
            best_composite_score = current_score
            best_model_path = path

    os.rename(best_model_path, "best_modelwu.pth")
    print(f"Saved best model with AUROC: {metrics['AUROC']:.4f}, F1: {metrics['F1']:.4f}")