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
# # 以下是你之前定义的模块代码，保持不变
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=2000):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(
#             torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe.unsqueeze(0))

#     def forward(self, x):
#         return x + self.pe[:, :x.size(1), :]

# class RoformerAttention(nn.Module):
#     def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1, init_cdr_weight=1.0):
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
#         self.register_buffer(
#             "inv_freq",
#             1.0 / (10000 ** (torch.arange(0, self.head_dim, 1).float() / self.head_dim)))
#         self.cdr_weight = nn.Parameter(torch.tensor(init_cdr_weight), requires_grad=True)

#     def rotate_half(self, x):
#         x1, x2 = x.chunk(2, dim=-1)
#         return torch.cat((-x2, x1), dim=-1)

#     def apply_rotary_pos_emb(self, x, sin_pos, cos_pos):
#         return (x * cos_pos) + (self.rotate_half(x) * sin_pos)

#     def forward(self, x, cdr_mask=None):
#         batch_size, seq_len, _ = x.size()
#         device = x.device
#         pos = torch.arange(seq_len, device=device).type_as(self.inv_freq)
#         sinusoid = torch.einsum('i,j->ij', pos, self.inv_freq)
#         sin_pos, cos_pos = sinusoid.sin(), sinusoid.cos()
#         sin_pos = sin_pos.unsqueeze(0).unsqueeze(0)
#         cos_pos = cos_pos.unsqueeze(0).unsqueeze(0)

#         Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

#         Q_rot = self.apply_rotary_pos_emb(Q, sin_pos, cos_pos)
#         K_rot = self.apply_rotary_pos_emb(K, sin_pos, cos_pos)

#         attn_scores = torch.matmul(Q_rot, K_rot.transpose(-1, -2)) / math.sqrt(self.head_dim)
#         if cdr_mask is not None:
#             attn_scores = attn_scores * (1 + cdr_mask * self.cdr_weight)
#         attn_weights = torch.softmax(attn_scores, dim=-1)
#         attn_output = torch.matmul(self.dropout(attn_weights), V)
#         attn_output = attn_output.transpose(1, 2).contiguous()
#         attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)
#         return self.out(attn_output)

# class GlobalAttention(nn.Module):
#     def __init__(self, antigen_embed_dim, hidden_dim=500, num_heads=2):  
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
# class CrossAttention(nn.Module):
#     def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1):
#         super().__init__()
#         self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout_rate)

#     def forward(self, query, key, value):
#         query = query.permute(1, 0, 2)
#         key = key.permute(1, 0, 2)
#         value = value.permute(1, 0, 2)
#         attn_output, _ = self.attention(query, key, value)
#         attn_output = attn_output.permute(1, 0, 2)
#         return attn_output

# class MultimodalFusionLayer(nn.Module):
#     def __init__(self, input_dim_light, input_dim_heavy, input_dim_antigen, hidden_dim=500, num_heads=8):
#         super().__init__()
#         self.fc_light = nn.Linear(input_dim_light, hidden_dim)
#         self.fc_heavy = nn.Linear(input_dim_heavy, hidden_dim)
#         self.fc_antigen = nn.Linear(input_dim_antigen, hidden_dim)
        
#         self.cross_attention_light = CrossAttention(hidden_dim, num_heads)
#         self.cross_attention_heavy = CrossAttention(hidden_dim, num_heads)
#         self.cross_attention_antigen = CrossAttention(hidden_dim, num_heads)
        
#         self.pool = nn.AdaptiveMaxPool1d(1)
#         self.fc_fusion = nn.Linear(hidden_dim * 3, 256)  # 修改输出维度为256
#         self.layer_norm = nn.LayerNorm(256)
        
#     def forward(self, light_chain, heavy_chain, antigen):
#         light_chain = self.fc_light(light_chain)
#         heavy_chain = self.fc_heavy(heavy_chain)
#         antigen = self.fc_antigen(antigen)
        
#         light_to_antigen = self.cross_attention_light(light_chain, antigen, antigen)
#         heavy_to_antigen = self.cross_attention_heavy(heavy_chain, antigen, antigen)
#         antigen_to_both = self.cross_attention_antigen(antigen, torch.cat([light_chain, heavy_chain], dim=1), 
#                                                      torch.cat([light_chain, heavy_chain], dim=1))
        
#         light_pooled = self.pool(light_to_antigen.transpose(1, 2)).squeeze(-1)
#         heavy_pooled = self.pool(heavy_to_antigen.transpose(1, 2)).squeeze(-1)
#         antigen_pooled = self.pool(antigen_to_both.transpose(1, 2)).squeeze(-1)
        
#         fused_features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=-1)
#         return self.layer_norm(self.fc_fusion(fused_features))

# class GPClassifier(ApproximateGP):
#     def __init__(self, input_dim=256):
#         # 初始化inducing points
#         inducing_points = torch.randn(128, input_dim)
        
#         variational_distribution = CholeskyVariationalDistribution(
#             num_inducing_points=128,
#             batch_shape=torch.Size([2]))
        
#         variational_strategy = VariationalStrategy(
#             self,
#             inducing_points=inducing_points,
#             variational_distribution=variational_distribution,
#             learn_inducing_locations=True)
        
#         super().__init__(variational_strategy)
        
#         self.mean_module = ConstantMean(batch_shape=torch.Size([2]))
#         self.covar_module = ScaleKernel(
#             RBFKernel(ard_num_dims=input_dim, batch_shape=torch.Size([2])),
#             batch_shape=torch.Size([2]))
        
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
#     def __init__(self, cdr_boundaries_light, cdr_boundaries_heavy, num_heads=2,
#                  embed_dim=532, antigen_embed_dim=500, hidden_dim=500):
#         super().__init__()
#         self.cdr_boundaries_light = cdr_boundaries_light
#         self.cdr_boundaries_heavy = cdr_boundaries_heavy
#         self.roformer_light = RoformerAttention(embed_dim, num_heads)
#         self.roformer_heavy = RoformerAttention(embed_dim, num_heads)
#         self.global_attention = GlobalAttention(antigen_embed_dim, hidden_dim, num_heads)
#         self.fusion = MultimodalFusionLayer(
#             input_dim_light=embed_dim,
#             input_dim_heavy=embed_dim,
#             input_dim_antigen=antigen_embed_dim,
#             hidden_dim=hidden_dim,
#             num_heads=num_heads)
        
#         # 初始化GPClassifier，可以预先知道fusion输出是256维
#         self.gp_classifier = GPClassifier(input_dim=256)  # 明确指定维度
#         self.calibrator = nn.Sequential(
#             nn.Linear(1, 1),
#             nn.Sigmoid())

#     def create_cdr_mask(self, batch_size, num_heads, seq_length, cdr_boundaries, device):
#         mask = torch.zeros(seq_length, seq_length, dtype=torch.float32, device=device)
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
#             fused_features = fused_features.mean(dim=1)  # 或者使用.view()取决于您的需求
            
#         # 获取潜在分布
#         latent_pred = self.gp_classifier(fused_features)
        
#         # 单独计算logits
#         logits = (fused_features @ self.gp_classifier.output_weights.t()) + self.gp_classifier.output_bias
#         logits = logits.t()  # 转为[2, batch_size]
        
#         prob = self.calibrator(logits.mean(dim=0).unsqueeze(-1))
        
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
        
#         # 优化器
#         self.gp_optimizer = torch.optim.Adam([
#             {'params': model.gp_classifier.parameters()},
#             {'params': model.calibrator.parameters()}
#         ], lr=params['gp_lr'])
        
#         self.feature_optimizer = torch.optim.AdamW([
#             {'params': model.roformer_light.parameters()},
#             {'params': model.roformer_heavy.parameters()},
#             {'params': model.global_attention.parameters()},
#             {'params': model.fusion.parameters()}
#         ], lr=params['feature_lr'])
        
#         self.best_recall = 0.0
#         self.best_model_path = "bestmodelxin.pth"

#     def fgsm_attack(self, input_data, epsilon, gradient):
#         """
#         FGSM 对抗样本生成函数
#         :param input_data: 输入数据
#         :param epsilon: 扰动大小
#         :param gradient: 损失函数相对于输入数据的梯度
#         :return: 对抗样本
#         """
#         # 根据梯度的符号添加扰动
#         sign_gradient = gradient.sign()
#         perturbed_data = input_data + epsilon * sign_gradient
#         return perturbed_data

#     def train_epoch(self, epsilon=0.05):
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
            
#             # 设置 requires_grad=True
#             inputs['light'].requires_grad = True
#             inputs['heavy'].requires_grad = True
#             inputs['antigen'].requires_grad = True
            
#             self.feature_optimizer.zero_grad()
#             self.gp_optimizer.zero_grad()
            
#             # 正常样本的前向传播
#             outputs = self.model(**inputs)
            
#             # 计算损失
#             gp_loss = -self.mll(outputs["latent"], targets).mean()  # 取均值
#             bce_loss = torch.nn.functional.binary_cross_entropy(outputs["prob"], targets)
#             loss = gp_loss + bce_loss
            
#             # 计算梯度
#             loss.backward()
            
#             # 获取梯度
#             light_grad = inputs['light'].grad.data
#             heavy_grad = inputs['heavy'].grad.data
#             antigen_grad = inputs['antigen'].grad.data
            
#             # 生成对抗样本
#             light_adv = self.fgsm_attack(inputs['light'], epsilon, light_grad)
#             heavy_adv = self.fgsm_attack(inputs['heavy'], epsilon, heavy_grad)
#             antigen_adv = self.fgsm_attack(inputs['antigen'], epsilon, antigen_grad)
            
#             # 对抗样本的前向传播
#             adv_inputs = {
#                 'light': light_adv,
#                 'heavy': heavy_adv,
#                 'antigen': antigen_adv
#             }
#             outputs_adv = self.model(**adv_inputs)
            
#             # 计算对抗样本的损失
#             gp_loss_adv = -self.mll(outputs_adv["latent"], targets).mean()  # 取均值
#             bce_loss_adv = torch.nn.functional.binary_cross_entropy(outputs_adv["prob"], targets)
#             loss_adv = gp_loss_adv + bce_loss_adv
            
#             # 再次计算梯度并更新模型
#             loss_adv.backward()
#             self.feature_optimizer.step()
#             self.gp_optimizer.step()
            
#             total_loss += loss_adv.item()
        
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
#         best_model_path = f"{fold}_modelxin.pth"

#         for epoch in range(epochs):
#             train_loss = self.train_epoch(epsilon=0.05)
#             val_metrics = self.evaluate(self.val_loader)

#             print(f"\nEpoch {epoch + 1}/{epochs}")
#             print(f"Train Loss: {train_loss:.4f}")
#             print("Validation Metrics:")
#             for name, value in val_metrics.items():
#                 print(f"{name}: {value:.4f}")

#             if val_metrics['AUROC'] > best_score and val_metrics['F1'] > best_score:
#                 best_score = min(val_metrics['AUROC'], val_metrics['F1'])
#                 torch.save(self.model.state_dict(), best_model_path)
#                 print(f"Saved new best model for fold {fold} with AUROC: {val_metrics['AUROC']:.4f}, F1: {val_metrics['F1']:.4f}")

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
#     DATA_PATH = "/tmp/AbAg/data/train3_xin.pt"

#     full_dataset = AbAgDataset(DATA_PATH)

#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#     fold_metrics = []
#     best_model_paths = []
#     all_fold_metrics = []  # 用于保存每个 fold 的验证指标

#     for fold, (train_indices, val_indices) in enumerate(kf.split(full_dataset)):
#         print(f"\n=== Fold {fold + 1}/5 ===")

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
#             # embed_dim=576,
#             # antigen_embed_dim=480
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

#     os.rename(best_model_path, "bestmodelxin.pth")
#     print(f"Saved best model from all folds with AUROC: {metrics['AUROC']:.4f}, F1: {metrics['F1']:.4f}")


# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
# import numpy as np
# from sklearn.model_selection import KFold
# import gpytorch
# import os
# from torch.utils.data import Dataset, DataLoader, Subset
# from gpytorch.kernels import RBFKernel, ScaleKernel
# from gpytorch.means import ConstantMean
# from gpytorch.mlls import VariationalELBO
# from gpytorch.distributions import MultivariateNormal
# from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
# from gpytorch.models import ApproximateGP

# # === 动态填充函数 ===
# def dynamic_pad_collate(batch, max_lengths):
#     padded_batch = {'light': [], 'heavy': [], 'antigen': [], 'label': []}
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

# # === 自定义数据集类 ===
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
#     def __getitem__(self, idx: int):
#         return {k: self.data[k][idx] for k in self.data}

# # === CDR序号获取函数 ===
# def getCDRPos(_loop, cdr_scheme='chothia'):
#     # 只保留chothia方案
#     CDRS = {
#         'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
#         'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#         'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '95G', '95H', '95I', '95J', '96', '97'],
#         'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32'],
#         'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M', '52N', '52O', '53', '54', '55', '56'],
#         'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#     }
#     return CDRS[_loop]

# # === 基础位置编码 ===
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=2000):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe.unsqueeze(0))

#     def forward(self, x):
#         return x + self.pe[:, :x.size(1), :]

# # === Roformer Attention（连CDR mask带可训练权重）===
# class RoformerAttention(nn.Module):
#     def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1, init_cdr_weight=1.0):
#         super().__init__()
#         assert embed_dim % num_heads == 0
#         self.num_heads = num_heads
#         self.head_dim = embed_dim // num_heads
#         self.embed_dim = embed_dim
#         self.query = nn.Linear(embed_dim, embed_dim)
#         self.key   = nn.Linear(embed_dim, embed_dim)
#         self.value = nn.Linear(embed_dim, embed_dim)
#         self.out   = nn.Linear(embed_dim, embed_dim)
#         self.dropout = nn.Dropout(dropout_rate)
#         self.cdr_weight = nn.Parameter(torch.tensor(init_cdr_weight), requires_grad=True)
#     def forward(self, x, cdr_mask=None):
#         batch_size, seq_len, _ = x.size()
#         Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
#         if cdr_mask is not None:
#             attn_scores = attn_scores * (1 + cdr_mask * self.cdr_weight)
#         attn_weights = torch.softmax(attn_scores, dim=-1)
#         attn_output = torch.matmul(self.dropout(attn_weights), V)
#         attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
#         return self.out(attn_output)

# # === 全局Attention for Antigen ===
# class GlobalAttention(nn.Module):
#     def __init__(self, antigen_embed_dim, hidden_dim=500, num_heads=2):
#         super().__init__()
#         self.fc_antigen = nn.Linear(antigen_embed_dim, hidden_dim)
#         self.position_enc = PositionalEncoding(hidden_dim)
#         self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads)
#         self.layer_norm = nn.LayerNorm(hidden_dim)
#     def forward(self, antigen_features):
#         if antigen_features.dim() == 3:
#             batch_size, seq_len, feat_dim = antigen_features.shape
#             antigen_features = antigen_features.view(-1, feat_dim)
#             x = self.fc_antigen(antigen_features)
#             x = x.view(batch_size, seq_len, -1)
#         else:
#             x = self.fc_antigen(antigen_features)
#         x = self.position_enc(x)
#         x = x.permute(1, 0, 2)
#         attn_output, _ = self.self_attn(x, x, x)
#         attn_output = attn_output.permute(1, 0, 2)
#         attn_output = self.layer_norm(attn_output + x.permute(1, 0, 2))
#         return attn_output

# # === 多模态融合层 ===
# class MultimodalFusionLayer(nn.Module):
#     def __init__(self, input_dim_light, input_dim_heavy, input_dim_antigen, hidden_dim=500):
#         super().__init__()
#         self.fc_light   = nn.Linear(input_dim_light, hidden_dim)
#         self.fc_heavy   = nn.Linear(input_dim_heavy, hidden_dim)
#         self.fc_antigen = nn.Linear(input_dim_antigen, hidden_dim)
#         self.pool = nn.AdaptiveMaxPool1d(1)
#         self.fc_fusion = nn.Linear(hidden_dim * 3, 256)
#         self.layer_norm = nn.LayerNorm(256)
#     def forward(self, light_chain, heavy_chain, antigen):
#         light_chain = self.fc_light(light_chain)
#         heavy_chain = self.fc_heavy(heavy_chain)
#         antigen     = self.fc_antigen(antigen)
#         light_pooled   = self.pool(light_chain.transpose(1, 2)).squeeze(-1)
#         heavy_pooled   = self.pool(heavy_chain.transpose(1, 2)).squeeze(-1)
#         antigen_pooled = self.pool(antigen.transpose(1, 2)).squeeze(-1)
#         fused_features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=-1)
#         return self.layer_norm(self.fc_fusion(fused_features))

# # === GP Classifier Head ===
# class GPClassifier(ApproximateGP):
#     def __init__(self, input_dim=256):
#         inducing_points = torch.randn(128, input_dim)
#         variational_distribution = CholeskyVariationalDistribution(128, batch_shape=torch.Size([2]))
#         variational_strategy = VariationalStrategy(self, inducing_points, variational_distribution, learn_inducing_locations=True)
#         super().__init__(variational_strategy)
#         self.mean_module  = ConstantMean(batch_shape=torch.Size([2]))
#         self.covar_module = ScaleKernel(
#             RBFKernel(ard_num_dims=input_dim, batch_shape=torch.Size([2])),
#             batch_shape=torch.Size([2]))
#         self.output_weights = nn.Parameter(torch.randn(2, input_dim))
#         self.output_bias    = nn.Parameter(torch.zeros(2))
#         self.input_dim = input_dim
#     def forward(self, x):
#         if x.dim() != 2:
#             x = x.view(-1, self.input_dim)
#         x_expanded = x.unsqueeze(0).expand(2, -1, -1)
#         mean_x = self.mean_module(x_expanded)
#         covar_x = self.covar_module(x_expanded)
#         latent_pred = MultivariateNormal(mean_x, covar_x)
#         return latent_pred

# # === 主模型 ===
# class AntigenAntibodyAffinityModel(nn.Module):
#     def __init__(self, cdr_boundaries_light, cdr_boundaries_heavy, num_heads=2,
#                  embed_dim=576, antigen_embed_dim=480, hidden_dim=500):
#         super().__init__()
#         self.cdr_boundaries_light = cdr_boundaries_light
#         self.cdr_boundaries_heavy = cdr_boundaries_heavy
#         self.roformer_light = RoformerAttention(embed_dim, num_heads)
#         self.roformer_heavy = RoformerAttention(embed_dim, num_heads)
#         self.global_attention = GlobalAttention(antigen_embed_dim, hidden_dim, num_heads)
#         self.fusion = MultimodalFusionLayer(
#             input_dim_light=embed_dim,
#             input_dim_heavy=embed_dim,
#             input_dim_antigen=hidden_dim,
#             hidden_dim=hidden_dim)
#         self.gp_classifier = GPClassifier(input_dim=256)
#         self.calibrator = nn.Sequential(nn.Linear(1, 1), nn.Sigmoid())

#     def create_cdr_mask(self, batch_size, num_heads, seq_length, cdr_boundaries, device):
#         mask = torch.zeros(seq_length, seq_length, dtype=torch.float32, device=device)
#         for cdr in cdr_boundaries:
#             for pos in cdr:
#                 if pos.isdigit():
#                     pos_index = int(pos)
#                     if pos_index < seq_length:  # 避免越界
#                         mask[pos_index, pos_index] = 1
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
#             batch_size, self.roformer_heavy.num_heads, seq_length_heavy, self.cdr_boundaries_heavy, heavy.device)
#         cdr_mask_light = self.create_cdr_mask(
#             batch_size, self.roformer_light.num_heads, seq_length_light, self.cdr_boundaries_light, light.device)
#         light_cdr = self.roformer_light(light, cdr_mask_light)
#         heavy_cdr = self.roformer_heavy(heavy, cdr_mask_heavy)
#         antigen_global = self.global_attention(antigen)
#         fused_features = self.fusion(light_cdr, heavy_cdr, antigen_global)
#         if fused_features.dim() > 2:
#             fused_features = fused_features.mean(dim=1)
#         latent_pred = self.gp_classifier(fused_features)
#         logits = (fused_features @ self.gp_classifier.output_weights.t()) + self.gp_classifier.output_bias
#         logits = logits.t()
#         prob = self.calibrator(logits.mean(dim=0).unsqueeze(-1))
#         return {
#             "prob": prob.squeeze(-1),
#             "latent": latent_pred,
#             "logits": logits,
#             "fused_features": fused_features  # 这里加上这行
#         }

# # === 不确定性指标相关 ===
# def compute_ruc_e(predicted_probs, true_labels, n_bins=10):
#     predicted_probs = np.array(predicted_probs)
#     true_labels = np.array(true_labels)
#     bins = np.linspace(0, 1, n_bins + 1)
#     ruce = 0.0
#     bin_stats = []
#     for i in range(n_bins):
#         bin_lower = bins[i]
#         bin_upper = bins[i+1]
#         mask = (predicted_probs >= bin_lower) & (predicted_probs < bin_upper)
#         n_in_bin = np.sum(mask)
#         if n_in_bin == 0:
#             continue
#         avg_conf = np.mean(predicted_probs[mask])
#         acc = np.mean(true_labels[mask])
#         bin_stats.append({"bin": (bin_lower, bin_upper), "avg_conf": avg_conf, "acc": acc, "count": n_in_bin})
#         ruce += np.abs(acc - avg_conf) * n_in_bin
#     ruce = ruce / len(true_labels)
#     return ruce, bin_stats

# # === 模型Trainer类 ===
# class EnhancedModelTrainer:
#     def __init__(self, model, train_loader, val_loader, test_loader, params, device):
#         self.model = model.to(device)
#         self.train_loader = train_loader
#         self.val_loader = val_loader
#         self.test_loader = test_loader
#         self.device = device
#         self.likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)
#         self.mll = gpytorch.mlls.VariationalELBO(
#             self.likelihood,
#             model.gp_classifier,
#             num_data=len(train_loader.dataset))
#         self.gp_loss_weight = params.get("gp_loss_weight", 1.0)
#         self.bce_loss_weight = params.get("bce_loss_weight", 0.5)
#         self.gp_optimizer = torch.optim.Adam([
#             {'params': model.gp_classifier.parameters()},
#             {'params': model.calibrator.parameters()}
#         ], lr=params['gp_lr'])
#         self.feature_optimizer = torch.optim.AdamW([
#             {'params': model.roformer_light.parameters()},
#             {'params': model.roformer_heavy.parameters()},
#             {'params': model.global_attention.parameters()},
#             {'params': model.fusion.parameters()}
#         ], lr=params['feature_lr'])
#     def train_epoch(self):
#         self.model.train()
#         self.likelihood.train()
#         total_loss = 0
#         for batch in self.train_loader:
#             inputs = {
#                 'light': batch['light'].to(self.device),
#                 'heavy': batch['heavy'].to(self.device),
#                 'antigen': batch['antigen'].to(self.device)
#             }
#             targets = batch['label'].float().to(self.device)
#             self.feature_optimizer.zero_grad()
#             self.gp_optimizer.zero_grad()
#             outputs = self.model(**inputs)
#             gp_loss = -self.mll(outputs["latent"], targets).mean()
#             bce_loss = F.binary_cross_entropy(outputs["prob"], targets)
#             loss = self.gp_loss_weight * gp_loss + self.bce_loss_weight * bce_loss
#             loss.backward()
#             self.feature_optimizer.step()
#             self.gp_optimizer.step()
#             total_loss += loss.item()
#         return total_loss / len(self.train_loader)
#     def evaluate(self, loader, return_detailed=False):
#         self.model.eval()
#         self.likelihood.eval()
#         probs, targets, variances = [], [], []
#         with torch.no_grad(), gpytorch.settings.fast_pred_var():
#             for batch in loader:
#                 inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
#                 targets_batch = batch['label'].float().to(self.device)
#                 outputs = self.model(**inputs)
#                 probs.append(outputs["prob"].cpu())
#                 targets.append(targets_batch.cpu())
#                 latent_dist = outputs["latent"]
#                 post_var = latent_dist.covariance_matrix.mean(dim=0).diag()
#                 variances.append(post_var.cpu())
#         probs = torch.cat(probs)
#         targets = torch.cat(targets)
#         variances = torch.cat(variances)
#         y_pred = (probs > 0.55).numpy()
#         y_true = targets.numpy()
#         y_prob = probs.numpy()
#         y_var  = variances.numpy()
#         auroc = roc_auc_score(y_true, y_prob)
#         acc = accuracy_score(y_true, y_pred)
#         precision = precision_score(y_true, y_pred)
#         recall = recall_score(y_true, y_pred)
#         f1 = f1_score(y_true, y_pred)
#         ece = self.compute_ece(probs, targets)
#         ruce, rucelist = compute_ruc_e(y_prob, y_true, n_bins=10)
#         brier = np.mean((y_prob - y_true) ** 2)
#         nll = -np.mean(y_true * np.log(y_prob + 1e-9) + (1 - y_true) * np.log(1 - y_prob + 1e-9))
#         metrics = {
#             'AUROC': auroc,
#             'Accuracy': acc,
#             'Precision': precision,
#             'Recall': recall,
#             'F1': f1,
#             'ECE': ece,
#             'RUCE': ruce,
#             'Brier': brier,
#             'NLL': nll
#         }
#         if return_detailed:
#             metrics.update({
#                 'probs': y_prob,
#                 'targets': y_true,
#                 'variances': y_var,
#                 'rucelist': rucelist
#             })
#         return metrics
#     def compute_ece(self, probs, labels, n_bins=15):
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
#         best_model_path = f"best_fold{fold}_modelxin.pth"
#         for epoch in range(epochs):
#             train_loss = self.train_epoch()
#             val_metrics = self.evaluate(self.val_loader)
#             print(f"\nEpoch {epoch + 1}/{epochs}")
#             print(f"Train Loss: {train_loss:.4f}")
#             print("Validation Metrics:")
#             for name, value in val_metrics.items():
#                 print(f"{name}: {value:.4f}")
#             current_score = min(val_metrics['AUROC'], val_metrics['F1'])
#             if current_score > best_score:
#                 best_score = current_score
#                 torch.save(self.model.state_dict(), best_model_path)
#                 print(f"Saved new best model for fold {fold}")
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
#     DATA_PATH = "/tmp/AbAg/data/train3_xin.pt"
#     full_dataset = AbAgDataset(DATA_PATH)
#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#     fold_metrics = []
#     best_model_paths = []
#     all_fold_metrics = []
#     for fold, (train_indices, val_indices) in enumerate(kf.split(full_dataset)):
#         print(f"\n=== Fold {fold + 1}/5 ===")
#         train_dataset = Subset(full_dataset, train_indices)
#         val_dataset   = Subset(full_dataset, val_indices)
#         max_lengths = {
#             'light': full_dataset.data['light'].shape[1],
#             'heavy': full_dataset.data['heavy'].shape[1],
#             'antigen': full_dataset.data['antigen'].shape[1]
#         }
#         def collate_fn(batch): return dynamic_pad_collate(batch, max_lengths)
#         train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
#         val_loader   = DataLoader(val_dataset, batch_size=32, collate_fn=collate_fn)
#         cdr_boundaries_heavy = [getCDRPos('H1', cdr_scheme='chothia'), getCDRPos('H2', cdr_scheme='chothia'), getCDRPos('H3', cdr_scheme='chothia')]
#         cdr_boundaries_light = [getCDRPos('L1', cdr_scheme='chothia'), getCDRPos('L2', cdr_scheme='chothia'), getCDRPos('L3', cdr_scheme='chothia')]
#         model = AntigenAntibodyAffinityModel(
#             cdr_boundaries_light, cdr_boundaries_heavy, embed_dim=576, antigen_embed_dim=480).to(device)
#         trainer = EnhancedModelTrainer(
#             model=model,
#             train_loader=train_loader,
#             val_loader=val_loader,
#             test_loader=val_loader,
#             params={
#                 "gp_lr": 1e-3,
#                 "feature_lr": 1e-5,
#                 "gp_loss_weight": 1.0,
#                 "bce_loss_weight": 0.2
#             },
#             device=device
#         )
#         best_model_path = trainer.train(epochs=50, fold=fold + 1)
#         best_model_paths.append(best_model_path)
#         val_metrics = trainer.evaluate(val_loader)
#         fold_metrics.append(val_metrics)
#         all_fold_metrics.append(val_metrics)
#         print(f"\n=== Fold {fold + 1} Validation Metrics ===")
#         for name, value in val_metrics.items():
#             print(f"{name}: {value:.4f}")
#     # 选综合AUROC/F1最优模型
#     best_model_idx = np.argmax([min(m['AUROC'], m['F1']) for m in fold_metrics])
#     print(f"\nBest fold: {best_model_idx + 1}, loading its model.")
#     model.load_state_dict(torch.load(best_model_paths[best_model_idx]))
#     trainer.model = model
#     # ========== 导出详细样本分析与高可信-高不确定样本示例 ==========
#     trainer.model.eval()
#     detailed = trainer.evaluate(val_loader, return_detailed=True)
#     y_prob = detailed['probs']
#     y_var = detailed['variances']
#     y_true = detailed['targets']
#     idx_high_aff = np.where(y_prob > 0.7)[0]
#     combined = [(i, y_prob[i], y_var[i], y_true[i]) for i in idx_high_aff]
#     combined_sorted = sorted(combined, key=lambda x: -x[2])
#     print("\nTop high affinity (prob>0.7) with highest uncertainty (GP variance):")
#     print("idx\tprob\tvariance\ttrue_label")
#     for i, prob, var, label in combined_sorted[:10]:
#         print(f"{i}\t{prob:.4f}\t{var:.6f}\t{label:.0f}")
#     print("\nRUCE Calibration per bin:")
#     for b in detailed['rucelist']:
#         print(f"Bin {b['bin']}: pred_conf={b['avg_conf']:.3f}, real_acc={b['acc']:.3f}, count={b['count']}")
#     print(f"\nFinal ECE: {fold_metrics[best_model_idx]['ECE']:.4f}, RUCE: {fold_metrics[best_model_idx]['RUCE']:.4f}, Brier: {fold_metrics[best_model_idx]['Brier']:.4f}, NLL: {fold_metrics[best_model_idx]['NLL']:.4f}")


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import KFold
import numpy as np
import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood
from sklearn.metrics import (roc_auc_score, precision_score, 
                           recall_score, f1_score, confusion_matrix, 
                           balanced_accuracy_score)
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from collections import OrderedDict
import os
from typing import Dict, List, Tuple, Optional

# ---------- 数据相关类 ---------
class BalancedAbAgDataset(Dataset):
    def __init__(self, data_path: str, max_seq_length: Optional[Dict[str, int]] = None):
        """初始化数据集，自动平衡类别权重"""
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
            
        full_data = torch.load(data_path, map_location='cpu')
        full_data = {k: v.cpu() if torch.is_tensor(v) else v for k, v in full_data.items()}
        
        assert len(full_data['light']) == len(full_data['heavy']) == len(full_data['antigen']) == len(full_data['label'])
        
        if max_seq_length:
            for key in ['light', 'heavy', 'antigen']:
                if key in max_seq_length:
                    full_data[key] = full_data[key][:, :max_seq_length[key], :]
        
        self.data = OrderedDict({
            'light': full_data['light'],
            'heavy': full_data['heavy'],
            'antigen': full_data['antigen'],
            'label': full_data['label']
        })
        
        labels = self.data['label'].numpy()
        class_counts = np.bincount(labels.astype(int))
        self.class_weights = torch.tensor(1. / (class_counts + 1e-5), dtype=torch.float32)
        self.sample_weights = torch.tensor([self.class_weights[int(l)] for l in labels], dtype=torch.float32)
        
        self._normalize_data()
    
    def _normalize_data(self):
        """对输入数据进行标准化处理"""
        for key in ['light', 'heavy', 'antigen']:
            data = self.data[key]
            mean = data.mean(dim=(0,1), keepdim=True)
            std = data.std(dim=(0,1), keepdim=True) + 1e-8
            self.data[key] = (data - mean) / std
    
    def __len__(self):
        return len(self.data['label'])
    
    def __getitem__(self, idx):
        return {k: self.data[k][idx] for k in self.data}

# ---------- 网络结构 ---------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]

class EnhancedRoformerAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 4, dropout_rate: float = 0.2):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        
        self.query = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim))
        
        self.key = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim))
        
        self.value = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim))
        
        self.out = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim))
        
        self.cdr_weight = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor, cdr_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()
        residual = x
        
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        
        if cdr_mask is not None:
            attn_scores = attn_scores * (1 + cdr_mask * torch.sigmoid(self.cdr_weight))
        
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out(attn_output)
        
        return self.layer_norm(attn_output + residual)

class EnhancedGlobalAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, num_heads: int = 4, dropout_rate: float = 0.2):
        super().__init__()
        self.embed_dim = hidden_dim
        
        self.fc_input = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim * 2, hidden_dim))
        
        self.position_enc = PositionalEncoding(hidden_dim)
        
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, 
            num_heads, 
            dropout=dropout_rate,
            batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim * 2, hidden_dim))
        
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = self.fc_input(x)
        else:
            x = x.unsqueeze(1) if x.dim() == 1 else x
            x = self.fc_input(x)
            x = x.unsqueeze(1) if x.dim() == 2 else x
        
        x = self.position_enc(x)
        
        attn_output, _ = self.self_attn(x, x, x)
        x = x + self.dropout(attn_output)
        x = self.layer_norm1(x)
        
        ffn_output = self.ffn(x)
        x = x + self.dropout(ffn_output)
        x = self.layer_norm2(x)
        
        return x

class EnhancedFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_layers: int = 2, dropout_rate: float = 0.2):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else output_dim
            layers.extend([
                nn.Linear(in_dim, output_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(output_dim * 2, output_dim),
                nn.LayerNorm(output_dim)
            ])
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class EnhancedMultimodalFusion(nn.Module):
    def __init__(self, input_dim_light: int, input_dim_heavy: int, input_dim_antigen: int, 
                 hidden_dim: int = 512, dropout_rate: float = 0.2):
        super().__init__()
        self.fc_light = EnhancedFeatureExtractor(input_dim_light, hidden_dim, num_layers=2)
        self.fc_heavy = EnhancedFeatureExtractor(input_dim_heavy, hidden_dim, num_layers=2)
        self.fc_antigen = EnhancedFeatureExtractor(input_dim_antigen, hidden_dim, num_layers=2)
        
        self.attention_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=1))
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim))
    
    def forward(self, light_chain: torch.Tensor, heavy_chain: torch.Tensor, antigen: torch.Tensor) -> torch.Tensor:
        light_features = self.fc_light(light_chain)
        heavy_features = self.fc_heavy(heavy_chain)
        antigen_features = self.fc_antigen(antigen)
        
        light_weights = self.attention_pool(light_features)
        heavy_weights = self.attention_pool(heavy_features)
        antigen_weights = self.attention_pool(antigen_features)
        
        light_pooled = (light_features * light_weights).sum(dim=1)
        heavy_pooled = (heavy_features * heavy_weights).sum(dim=1)
        antigen_pooled = (antigen_features * antigen_weights).sum(dim=1)
        
        fused_features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=-1)
        return self.fusion(fused_features)

class EnhancedGPClassifier(ApproximateGP):
    def __init__(self, input_dim: int = 512, num_inducing_points: int = 256):
        variational_distribution = CholeskyVariationalDistribution(num_inducing_points)
        variational_strategy = VariationalStrategy(
            self,
            inducing_points=torch.randn(num_inducing_points, input_dim),
            variational_distribution=variational_distribution,
            learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        
        self.mean_module = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim * 2, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, 1))
        
        self.covar_module = ScaleKernel(
            RBFKernel(ard_num_dims=input_dim, 
                     lengthscale_prior=gpytorch.priors.GammaPrior(1.5, 3.0)),
            outputscale_prior=gpytorch.priors.GammaPrior(1.0, 0.5))
    
    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        mean_x = self.mean_module(x).squeeze(-1)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)

class EnhancedUncertaintyCalibrator(nn.Module):
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, dropout_rate: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
    
    def forward(self, variance: torch.Tensor) -> torch.Tensor:
        return self.net(variance.unsqueeze(-1)).squeeze(-1)

class EnhancedAntigenAntibodyModel(nn.Module):
    def __init__(self, cdr_boundaries_light: List[List[str]], cdr_boundaries_heavy: List[List[str]], 
                 num_heads: int = 4, embed_dim: int = 576, antigen_embed_dim: int = 480, 
                 hidden_dim: int = 512, dropout_rate: float = 0.2):
        super().__init__()
        self.cdr_boundaries_light = cdr_boundaries_light
        self.cdr_boundaries_heavy = cdr_boundaries_heavy
        
        self.input_norm_light = nn.LayerNorm(embed_dim)
        self.input_norm_heavy = nn.LayerNorm(embed_dim)
        self.input_norm_antigen = nn.LayerNorm(antigen_embed_dim)
        self.input_dropout = nn.Dropout(0.1)
        
        self.cdr_attention_light = nn.ModuleList([
            EnhancedRoformerAttention(embed_dim, num_heads, dropout_rate) 
            for _ in range(3)])
        self.cdr_attention_heavy = nn.ModuleList([
            EnhancedRoformerAttention(embed_dim, num_heads, dropout_rate) 
            for _ in range(3)])
        
        self.residual_fc_light = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim))
        self.residual_fc_heavy = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim))
        
        self.antigen_proj = nn.Sequential(
            nn.Linear(antigen_embed_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim))
        
        self.global_attention = EnhancedGlobalAttention(hidden_dim, hidden_dim, num_heads, dropout_rate)
        
        self.fusion = EnhancedMultimodalFusion(embed_dim, embed_dim, hidden_dim, hidden_dim, dropout_rate)
        
        self.gp_classifier = EnhancedGPClassifier(hidden_dim)
        
        self.uncertainty_calibrator = EnhancedUncertaintyCalibrator()
        
        self.class_balance = nn.Parameter(torch.tensor([1.0, 1.0]), requires_grad=True)
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=True)
    
    def create_cdr_mask(self, batch_size: int, num_heads: int, seq_length: int, 
                       cdr_boundaries: List[str], device: torch.device) -> torch.Tensor:
        mask = torch.zeros(seq_length, seq_length, dtype=torch.float32, device=device)
        for pos in cdr_boundaries:
            if pos.isdigit():
                pos_index = int(pos)
                if pos_index < seq_length:
                    mask[pos_index, pos_index] = 1
        return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, seq_length, seq_length)
    
    def forward(self, light: torch.Tensor, heavy: torch.Tensor, antigen: torch.Tensor) -> Dict[str, torch.Tensor]:
        light = self.input_norm_light(light)
        heavy = self.input_norm_heavy(heavy)
        antigen = self.input_norm_antigen(antigen)
        
        light = self.input_dropout(light)
        heavy = self.input_dropout(heavy)
        antigen = self.input_dropout(antigen)
        
        batch_size = light.size(0)
        
        light_features = []
        for i, cdr in enumerate(self.cdr_boundaries_light):
            mask = self.create_cdr_mask(batch_size, self.cdr_attention_light[i].num_heads, 
                                      light.size(1), cdr, light.device)
            feat = self.cdr_attention_light[i](light, mask)
            light_features.append(feat)
        light_features = torch.stack(light_features).mean(dim=0) + self.residual_fc_light(light)
        
        heavy_features = []
        for i, cdr in enumerate(self.cdr_boundaries_heavy):
            mask = self.create_cdr_mask(batch_size, self.cdr_attention_heavy[i].num_heads,
                                      heavy.size(1), cdr, heavy.device)
            feat = self.cdr_attention_heavy[i](heavy, mask)
            heavy_features.append(feat)
        heavy_features = torch.stack(heavy_features).mean(dim=0) + self.residual_fc_heavy(heavy)
        
        antigen = self.antigen_proj(antigen)
        antigen_features = self.global_attention(antigen)
        
        fused_features = self.fusion(light_features, heavy_features, antigen_features)
        
        latent_pred = self.gp_classifier(fused_features)
        
        logits = latent_pred.mean * (self.class_balance[1] / self.class_balance[0])
        calibrated_logits = logits / (self.temperature + 1e-5)
        
        return {
            "logits": calibrated_logits,
            "latent": latent_pred,
            "fused_features": fused_features,
            "uncertainty": self.uncertainty_calibrator(latent_pred.variance.unsqueeze(-1)).squeeze(-1),
            "temperature": self.temperature
        }

# ---------- 训练相关类 ---------
class DynamicEarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.005, warmup: int = 10):
        self.patience = patience
        self.min_delta = min_delta
        self.warmup = warmup
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.epoch = 0
    
    def __call__(self, current_score: float) -> bool:
        self.epoch += 1
        if self.epoch < self.warmup:
            return False
        
        if self.best_score is None:
            self.best_score = current_score
            return False
        
        if current_score > self.best_score + self.min_delta:
            self.best_score = current_score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return self.early_stop

class SpecificityAwareFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, 
                 label_smoothing: float = 0.1, specificity_target: float = 0.7,
                 specificity_weight: float = 0.3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.specificity_target = specificity_target
        self.specificity_weight = specificity_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = torch.sigmoid(inputs)
        p_t = torch.where(targets >= 0.5, p_t, 1 - p_t)
        focal_loss = self.alpha * (1 - p_t)**self.gamma * bce_loss
        
        with torch.no_grad():
            preds = (torch.sigmoid(inputs) > 0.5).float()
            specificity = ((preds == 0) & (targets < 0.5)).float().mean()
            penalty = F.relu(self.specificity_target - specificity)
        
        return focal_loss.mean() + self.specificity_weight * penalty

class AdvancedTrainer:
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, 
                 test_loader: DataLoader, params: Dict, device: torch.device):
        self.device = device
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.gp_likelihood = GaussianLikelihood().to(device)
        self.mll = gpytorch.mlls.VariationalELBO(
            self.gp_likelihood, 
            self.model.gp_classifier, 
            num_data=len(train_loader.dataset))
        
        self.criterion = SpecificityAwareFocalLoss(
            alpha=params['focal_alpha'],
            gamma=params['focal_gamma'],
            label_smoothing=params['label_smoothing'],
            specificity_target=params['specificity_target'],
            specificity_weight=params['specificity_weight']
        )
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=params['lr'],
            weight_decay=params['weight_decay'])
        
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(
                    self.optimizer, 
                    start_factor=0.01,
                    end_factor=1.0,
                    total_iters=params['warmup_epochs']),
                CosineAnnealingLR(
                    self.optimizer,
                    T_max=params['epochs'] - params['warmup_epochs'],
                    eta_min=params['min_lr'])
            ],
            milestones=[params['warmup_epochs']]
        )
        
        self.early_stopper = DynamicEarlyStopping(
            patience=params['early_stop_patience'],
            min_delta=params['min_delta'],
            warmup=params['warmup_epochs'])
        
        self.scaler = GradScaler()
        
        self.gp_loss_weight = params.get('gp_loss_weight', 0.5)
        self.accumulation_steps = params.get('accumulation_steps', 4)
        self.max_grad_norm = params.get('max_grad_norm', 1.0)
        self.spec_min_threshold = params.get('spec_min_threshold', 0.65)
        self.spec_weight = params.get('spec_weight', 0.2)
    
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.gp_likelihood.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad()
            
            with autocast():
                inputs = {
                    'light': batch['light'].to(self.device),
                    'heavy': batch['heavy'].to(self.device),
                    'antigen': batch['antigen'].to(self.device)
                }
                targets = batch['label'].float().to(self.device)
                
                outputs = self.model(**inputs)
                
                bce_loss = self.criterion(outputs["logits"].squeeze(), targets)
                gp_loss = -self.mll(outputs["latent"], targets).mean()
                loss = bce_loss + self.gp_loss_weight * gp_loss
                
                loss = loss / self.accumulation_steps
            
            self.scaler.scale(loss).backward()
            
            if (batch_idx + 1) % self.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                
                total_loss += loss.item() * self.accumulation_steps
                
                if batch_idx % 50 == 0:
                    print(f"[Epoch {epoch}][Batch {batch_idx}] Loss: {loss.item()*self.accumulation_steps:.4f} "
                          f"(BCE: {bce_loss.item():.4f}, GP: {gp_loss.item():.4f}, "
                          f"Temp: {outputs['temperature'].item():.2f})")
        
        if (batch_idx + 1) % self.accumulation_steps != 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            
            total_loss += loss.item() * ((batch_idx + 1) % self.accumulation_steps)
        
        self.scheduler.step()
        return total_loss / len(self.train_loader)
    
    # @staticmethod
    # def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    #     bin_boundaries = np.linspace(0, 1, n_bins + 1)
    #     bin_indices = np.digitize(probs, bin_boundaries[:-1])
        
    #     ece = 0.0
    #     for bin_idx in range(1, n_bins + 1):
    #         mask = bin_indices == bin_idx
    #         if np.sum(mask) > 0:
    #             bin_probs = probs[mask]
    #             bin_labels = labels[mask]
    #             avg_confidence = np.mean(bin_probs)
    #             avg_accuracy = np.mean(bin_labels)
    #             ece += np.abs(avg_accuracy - avg_confidence) * np.sum(mask)
        
    #     return ece / len(probs)

    # @staticmethod
    # def _compute_ruce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    #     bin_boundaries = np.linspace(0, 1, n_bins + 1)
    #     bin_indices = np.digitize(probs, bin_boundaries[:-1])
        
    #     ruce = 0.0
    #     for bin_idx in range(1, n_bins + 1):
    #         mask = bin_indices == bin_idx
    #         if np.sum(mask) > 0:
    #             bin_probs = probs[mask]
    #             bin_labels = labels[mask]
    #             avg_confidence = np.mean(bin_probs)
    #             avg_accuracy = np.mean(bin_labels)
    #             ruce += (avg_accuracy - avg_confidence)**2 * np.sum(mask)
        
    #     return np.sqrt(ruce / len(probs))
    def compute_ece(self, probs, labels, n_bins=15):
        """确保输入是PyTorch张量"""
        if not isinstance(probs, torch.Tensor):
            probs = torch.from_numpy(probs).float()
        if not isinstance(labels, torch.Tensor):
            labels = torch.from_numpy(labels).float()
        
        probs = probs.to(self.device)
        labels = labels.to(self.device)
        
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=self.device)
        ece = torch.zeros(1, device=self.device)
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i+1]
            in_bin = (probs > bin_lower) & (probs <= bin_upper)
            prop_in_bin = in_bin.float().mean()
            
            if prop_in_bin > 0:
                acc_in_bin = labels[in_bin].float().mean()
                conf_in_bin = probs[in_bin].mean()
                ece += torch.abs(conf_in_bin - acc_in_bin) * prop_in_bin
        
        return ece.item()

    def compute_ruce(self, probs, labels, n_bins=15):
        """确保输入是PyTorch张量"""
        if not isinstance(probs, torch.Tensor):
            probs = torch.from_numpy(probs).float()
        if not isinstance(labels, torch.Tensor):
            labels = torch.from_numpy(labels).float()
        
        probs = probs.to(self.device)
        labels = labels.to(self.device)
        
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=self.device)
        ruce = torch.zeros(1, device=self.device)
        total_var = torch.zeros(1, device=self.device)
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i+1]
            in_bin = (probs > bin_lower) & (probs <= bin_upper)
            
            if in_bin.any():
                bin_probs = probs[in_bin]
                bin_labels = labels[in_bin]
                bin_var = torch.var(bin_probs)
                bin_err = torch.abs(bin_probs.mean() - bin_labels.mean())
                
                ruce += bin_err * bin_var
                total_var += bin_var
        
        return (ruce / total_var).item() if total_var > 0 else 0.0

    def evaluate(self, loader: DataLoader, return_detailed: bool = False) -> Dict:
        self.model.eval()
        all_probs = []
        all_targets = []
        all_uncertainties = []

        with torch.no_grad():
            for batch in loader:
                targets = batch['label'].float().to(self.device)
                all_targets.append(targets.cpu())

        all_targets = torch.cat(all_targets).squeeze().numpy()

        mc_samples = 10
        for _ in range(mc_samples):
            batch_probs = []
            batch_uncertainties = []
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                for batch in loader:
                    inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                    outputs = self.model(**inputs)
                    probs = torch.sigmoid(outputs["logits"]).cpu()
                    uncertainties = outputs["uncertainty"].cpu()
                    batch_probs.append(probs)
                    batch_uncertainties.append(uncertainties)
            all_probs.append(torch.cat(batch_probs).squeeze())
            all_uncertainties.append(torch.cat(batch_uncertainties).squeeze())

        probs = torch.stack(all_probs).mean(dim=0).squeeze().numpy()
        
        epistemic_uncertainty = torch.stack(all_probs).std(dim=0).squeeze().numpy().mean()
        aleatoric_uncertainty = torch.mean(torch.stack(all_uncertainties)).item()
        
        # ece = self._compute_ece(probs, all_targets)
        # ruce = self._compute_ruce(probs, all_targets)
        ece = self.compute_ece(probs, all_targets)
        ruce = self.compute_ruce(probs, all_targets)
        
        best_metrics = None
        for threshold in np.linspace(0.3, 0.8, 51):
            y_pred = (probs > threshold).astype(int)
            
            tn, fp, fn, tp = confusion_matrix(all_targets, y_pred).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            metrics = {
                'Threshold': threshold,
                'F1': f1_score(all_targets, y_pred, zero_division=0),
                'Balanced_Accuracy': balanced_accuracy_score(all_targets, y_pred),
                'Precision': precision_score(all_targets, y_pred, zero_division=0),
                'Recall': sensitivity,
                'Specificity': specificity,
                'ECE': ece,
                'RUCE': ruce,
                'Epistemic_Uncertainty': epistemic_uncertainty,
                'Aleatoric_Uncertainty': aleatoric_uncertainty,
                'Confusion_Matrix': [[tn, fp], [fn, tp]]
            }
            
            # 新的选择标准
            selection_score = (
                0.4 * metrics['F1'] + 
                0.4 * metrics['Balanced_Accuracy'] + 
                0.2 * metrics['Specificity']
            )
            
            if (best_metrics is None or 
                (metrics['Specificity'] >= self.spec_min_threshold and 
                 selection_score > (0.4 * best_metrics['F1'] + 
                                  0.4 * best_metrics['Balanced_Accuracy'] + 
                                  0.2 * best_metrics['Specificity']))):
                best_metrics = metrics
        
        print("\n核心评估指标:")
        print(f"  最佳阈值: {best_metrics['Threshold']:.2f}")
        print(f"  F1分数: {best_metrics['F1']:.4f}")
        print(f"  平衡准确率: {best_metrics['Balanced_Accuracy']:.4f}")
        print(f"  精确率: {best_metrics['Precision']:.4f}")
        print(f"  召回率: {best_metrics['Recall']:.4f}")
        print(f"  特异性: {best_metrics['Specificity']:.4f}")
        print(f"  ECE: {best_metrics['ECE']:.4f}")
        print(f"  RUCE: {best_metrics['RUCE']:.4f}")
        print(f"  混淆矩阵:\n{np.array(best_metrics['Confusion_Matrix'])}")
        
        if return_detailed:
            return {
                'probs': probs,
                'targets': all_targets,
                'epistemic_uncertainty': epistemic_uncertainty,
                'aleatoric_uncertainty': aleatoric_uncertainty,
                **best_metrics
            }
        else:
            return best_metrics

    def train_and_validate(self, epochs: int, fold: int) -> Tuple[str, Dict]:
        best_score = -np.inf
        best_path = f"best_fold{fold}_modelxin.pth"
        best_metrics = None
        
        for epoch in range(1, epochs + 1):
            print(f"\n=== 第 {epoch} 轮训练 ===")
            
            train_loss = self.train_epoch(epoch)
            print(f"【第 {epoch} 轮】训练损失: {train_loss:.4f}")
            
            val_metrics = self.evaluate(self.val_loader)
            
            current_score = (
                0.4 * val_metrics['F1'] + 
                0.4 * val_metrics['Balanced_Accuracy'] + 
                0.2 * val_metrics['Specificity']
            )
            
            if self.early_stopper(current_score):
                print(f"早停触发，连续 {self.early_stopper.patience} 轮无改进")
                break
            
            if current_score > best_score:
                best_score = current_score
                best_metrics = val_metrics
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'likelihood_state_dict': self.gp_likelihood.state_dict(),
                    'metrics': val_metrics,
                    'epoch': epoch
                }, best_path)
                print(f"【第 {epoch} 轮】模型保存。")
        
        checkpoint = torch.load(best_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.gp_likelihood.load_state_dict(checkpoint['likelihood_state_dict'])
        
        print(f"\n训练结束，加载最优模型（第 {checkpoint['epoch']} 轮）。")
        test_metrics = self.evaluate(self.test_loader, return_detailed=True)
        
        return best_path, test_metrics

# ---------- 辅助函数 ---------
def getCDRPos(_loop: str, cdr_scheme: str = 'chothia') -> List[str]:
    CDRS = {
        'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
        'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
        'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '95G', '95H', '95I', '95J', '96', '97'],
        'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32'],
        'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M', '52N', '52O', '53', '54', '55', '56'],
        'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
    }
    return CDRS[_loop]

def dynamic_pad_collate(batch: List[Dict], max_lengths: Dict[str, int]) -> Dict[str, torch.Tensor]:
    padded_batch = {'light': [], 'heavy': [], 'antigen': [], 'label': []}
    for item in batch:
        for key in ['light', 'heavy', 'antigen']:
            seq = item[key]
            padded = torch.zeros((max_lengths[key], seq.shape[-1]))
            padded[:min(seq.shape[0], max_lengths[key])] = seq[:max_lengths[key]]
            padded_batch[key].append(padded)
        padded_batch['label'].append(item['label'])
    
    out = {
        'light': torch.stack(padded_batch['light']),
        'heavy': torch.stack(padded_batch['heavy']),
        'antigen': torch.stack(padded_batch['antigen']),
        'label': torch.tensor(padded_batch['label'], dtype=torch.float32)
    }
    
    for name in batch[0]:
        if name not in out:
            out[name] = [x[name] for x in batch]
    return out

# ---------- 主程序 ---------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    DATA_PATH = "/tmp/AbAg/data/train3_xin.pt"
    
    MAX_SEQ_LENGTHS = {
        'light': 200,
        'heavy': 200,
        'antigen': 200
    }
    
    full_dataset = BalancedAbAgDataset(DATA_PATH, max_seq_length=MAX_SEQ_LENGTHS)
    
    labels = full_dataset.data['label'].numpy()
    print(f"\n数据分布 - 正样本: {labels.sum()}, 负样本: {len(labels)-labels.sum()}")
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    best_model_paths = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
        print(f"\n=== Fold {fold_idx + 1} / 5 ===")
        
        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)
        
        train_weights = full_dataset.sample_weights[train_idx]
        train_sampler = WeightedRandomSampler(train_weights, len(train_weights))
        
        train_loader = DataLoader(
            train_subset,
            batch_size=32,
            sampler=train_sampler,
            collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=32,
            shuffle=False,
            collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
        )
        
        cdr_light = [getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')]
        cdr_heavy = [getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')]
        
        model = EnhancedAntigenAntibodyModel(
            cdr_light, cdr_heavy, 
            num_heads=4, 
            embed_dim=576, 
            antigen_embed_dim=480, 
            hidden_dim=512,
            dropout_rate=0.1
        ).to(device)
        
        trainer = AdvancedTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=val_loader,
            params={
                'lr': 1e-4,
                'weight_decay': 1e-3,
                'focal_alpha': 0.8,
                'focal_gamma': 2.0,
                'label_smoothing': 0.15,
                'specificity_target': 0.7,
                'specificity_weight': 0.3,
                'spec_min_threshold': 0.65,
                'spec_weight': 0.2,
                'epochs': 60,
                'warmup_epochs': 15,
                'min_lr': 1e-7,
                'early_stop_patience': 20,
                'min_delta': 0.002,
                'gp_loss_weight': 0.4,
                'accumulation_steps': 4,
                'max_grad_norm': 0.3
            },
            device=device
        )
        
        best_path, test_metrics = trainer.train_and_validate(epochs=60, fold=fold_idx + 1)
        best_model_paths.append(best_path)
        fold_metrics.append(test_metrics)
    
    # 选择最佳模型 - 使用新的加权标准
    best_idx = np.argmax([
        0.4 * m['F1'] + 0.4 * m['Balanced_Accuracy'] + 0.2 * m['Specificity'] 
        for m in fold_metrics
    ])
    print(f"\n最佳折为第 {best_idx + 1}，模型路径: {best_model_paths[best_idx]}")
    
    results = {
        'fold_metrics': fold_metrics,
        'best_model': best_model_paths[best_idx],
        'best_fold': best_idx + 1,
        'best_metrics': fold_metrics[best_idx]
    }
    torch.save(results, "final_resultsxin.pth")
    
    print("\n最佳模型性能:")
    print(f"  F1分数: {results['best_metrics']['F1']:.4f}")
    print(f"  平衡准确率: {results['best_metrics']['Balanced_Accuracy']:.4f}")
    print(f"  精确率: {results['best_metrics']['Precision']:.4f}")
    print(f"  召回率: {results['best_metrics']['Recall']:.4f}")
    print(f"  特异性: {results['best_metrics']['Specificity']:.4f}")
    print(f"  ECE: {results['best_metrics']['ECE']:.4f}")
    print(f"  RUCE: {results['best_metrics']['RUCE']:.4f}")
    print("\n训练完成，结果已保存。")

