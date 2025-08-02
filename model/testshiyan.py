# import torch
# from torch.utils.data import DataLoader,Dataset
# from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
# import numpy as np
# import gpytorch
# from typing import Dict, Tuple, List
# #from wucrossattention import AbAgDataset, AntigenAntibodyAffinityModel
# from TransGP import AbAgDataset, AntigenAntibodyAffinityModel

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

# def evaluate_model(test_data_path, model_path, device):
#     # 加载测试数据集
#     test_dataset = AbAgDataset(test_data_path)
#     test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

#     # 加载最佳模型
#     model = AntigenAntibodyAffinityModel(
#         cdr_boundaries_light=[
#             getCDRPos('L1', cdr_scheme='chothia'),
#             getCDRPos('L2', cdr_scheme='chothia'),
#             getCDRPos('L3', cdr_scheme='chothia')
#         ],
#         cdr_boundaries_heavy=[
#             getCDRPos('H1', cdr_scheme='chothia'),
#             getCDRPos('H2', cdr_scheme='chothia'),
#             getCDRPos('H3', cdr_scheme='chothia')
#         ],
#         embed_dim=576,  #bestmodel.pth
#         antigen_embed_dim=480  #bestmodel.pth
#         # embed_dim=60,
#         # antigen_embed_dim=500
#     ).to(device)

#     model.load_state_dict(torch.load(model_path))
#     model.eval()

#     # 初始化 likelihood
#     likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)

#     # 评估测试集
#     probs, targets = [], []
#     with torch.no_grad(), gpytorch.settings.fast_pred_var():
#         for batch in test_loader:
#             inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
#             targets_batch = batch['label'].float().to(device)
#             targets.append(targets_batch.cpu())

#             outputs = model(**inputs)
#             probs.append(outputs["prob"].cpu())

#     probs = torch.cat(probs)
#     targets = torch.cat(targets)

#     # 计算指标
#     auroc = roc_auc_score(targets.numpy(), probs.numpy())
#     acc = accuracy_score(targets.numpy(), (probs > 0.6).numpy())
#     precision = precision_score(targets.numpy(), (probs > 0.6).numpy())
#     recall = recall_score(targets.numpy(), (probs > 0.6).numpy())
#     f1 = f1_score(targets.numpy(), (probs > 0.6).numpy())
#     ece = compute_ece(probs, targets)  # 假设你已经定义了 compute_ece 函数

#     # 打印测试集指标
#     print("\n=== Test Metrics ===")
#     print(f"AUROC: {auroc:.4f}")
#     print(f"Accuracy: {acc:.4f}")
#     print(f"Precision: {precision:.4f}")
#     print(f"Recall: {recall:.4f}")
#     print(f"F1: {f1:.4f}")
#     print(f"ECE: {ece:.4f}")

# def compute_ece(probs, labels, n_bins=15):
#     """
#     计算 Expected Calibration Error (ECE)
#     """
#     device = probs.device
#     bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=device)
#     bin_lowers = bin_boundaries[:-1]
#     bin_uppers = bin_boundaries[1:]

#     ece = torch.zeros(1, device=device)
#     for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
#         in_bin = (probs > bin_lower) * (probs <= bin_upper)
#         prop_in_bin = in_bin.float().mean()

#         if prop_in_bin.item() > 0:
#             accuracy_in_bin = labels[in_bin].float().mean()
#             avg_confidence_in_bin = probs[in_bin].mean()
#             ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

#     return ece.item()

# if __name__ == "__main__":
#     # 初始化设备
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 测试数据路径和模型路径
# #     test_data_path = "/tmp/AbAg/data/abbind.pt"
#     test_data_path = "/tmp/AbAg/data/skempi.pt"
#     model_path = "1_model.pth"

#     # 评估模型
#     evaluate_model(test_data_path, model_path, device)

# import torch
# from torch.utils.data import DataLoader, Dataset
# from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
# import numpy as np
# import gpytorch
# from typing import Dict
# from TransGP import AntigenAntibodyAffinityModel  # 替换为你的模型路径

# # ========== 动态填充函数 ==========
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

# # ========== 数据集类 ==========
# class AbAgDataset(Dataset):
#     def __init__(self, data_path: str):
#         full_data = torch.load(data_path)
#         self.data = {
#             'light': full_data['light'],
#             'heavy': full_data['heavy'],
#             'antigen': full_data['antigen'],
#             'label': full_data['label']
#         }
#     def __len__(self):
#         return len(self.data['label'])
#     def __getitem__(self, idx: int):
#         return {k: self.data[k][idx] for k in self.data}

# # ========== CDR定义，要与训练一致 ==========
# def getCDRPos(_loop, cdr_scheme='chothia'):
#     CDRS = {
#         'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
#         'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#         'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F','95G', '95H', '95I', '95J', '96', '97'],
#         'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32'],
#         'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M','52N', '52O', '53', '54', '55', '56'],
#         'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#     }
#     return CDRS[_loop]

# # ========== ECE指标 ==========
# def compute_ece(probs, labels, n_bins=15):
#     device = probs.device
#     bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=device)
#     bin_lowers = bin_boundaries[:-1]
#     bin_uppers = bin_boundaries[1:]
#     ece = torch.zeros(1, device=device)
#     for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
#         in_bin = (probs > bin_lower) * (probs <= bin_upper)
#         prop_in_bin = in_bin.float().mean()
#         if prop_in_bin.item() > 0:
#             accuracy_in_bin = labels[in_bin].float().mean()
#             avg_confidence_in_bin = probs[in_bin].mean()
#             ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
#     return ece.item()

# # ========== RUCE指标 ==========
# def compute_ruc_e(predicted_probs, true_labels, n_bins=10):
#     predicted_probs = np.array(predicted_probs)
#     true_labels = np.array(true_labels)
#     bins = np.linspace(0, 1, n_bins + 1)
#     ruce = 0.0
#     for i in range(n_bins):
#         bin_lower = bins[i]
#         bin_upper = bins[i+1]
#         mask = (predicted_probs >= bin_lower) & (predicted_probs < bin_upper)
#         n_in_bin = np.sum(mask)
#         if n_in_bin == 0:
#             continue
#         avg_conf = np.mean(predicted_probs[mask])
#         acc = np.mean(true_labels[mask])
#         ruce += np.abs(acc - avg_conf) * n_in_bin
#     ruce = ruce / len(true_labels)
#     return ruce

# # ========== 模型在数据集上的指标评估 ==========
# @torch.no_grad()
# def evaluate_model_on_dataset(model, dataloader, device, threshold=0.6):
#     model.eval()
#     probs = []
#     targets = []
#     with gpytorch.settings.fast_pred_var():
#         for batch in dataloader:
#             inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
#             targets_batch = batch['label'].float().to(device)
#             targets.append(targets_batch.cpu())
#             outputs = model(**inputs)
#             probs.append(outputs["prob"].cpu())
#     probs = torch.cat(probs)
#     targets = torch.cat(targets)
#     y_true = targets.numpy()
#     y_prob = probs.numpy()
#     y_pred = (y_prob > threshold).astype(int)
#     metrics = {
#         'AUROC': roc_auc_score(y_true, y_prob),
#         'Accuracy': accuracy_score(y_true, y_pred),
#         'Precision': precision_score(y_true, y_pred, zero_division=0),
#         'Recall': recall_score(y_true, y_pred, zero_division=0),
#         'F1': f1_score(y_true, y_pred, zero_division=0),
#         'ECE': compute_ece(probs, targets),
#         'RUCE': compute_ruc_e(y_prob, y_true, n_bins=10)
#     }
#     return metrics

# # ========== 主流程 ==========
# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     external_data_path = '/tmp/AbAg/data/benchmark.pt' # 修改成你的新数据
#     model_paths = [f"best_fold{i+1}_modelxin.pth" for i in range(5)]

#     # 加载新数据集并设置pad方式
#     external_dataset = AbAgDataset(external_data_path)
#     max_lengths = {
#         'light': external_dataset.data['light'].shape[1],
#         'heavy': external_dataset.data['heavy'].shape[1],
#         'antigen': external_dataset.data['antigen'].shape[1]
#     }
#     def collate_fn(batch): return dynamic_pad_collate(batch, max_lengths)
#     external_loader = DataLoader(external_dataset, batch_size=32, collate_fn=collate_fn)

#     cdr_boundaries_light = [getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')]
#     cdr_boundaries_heavy = [getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')]

#     best_score = -float("inf")
#     best_model_path = None
#     best_metrics = None

#     print("\n=== Per-Model Evaluation Results on External Dataset ===")
#     for i, model_path in enumerate(model_paths):
#         model = AntigenAntibodyAffinityModel(
#             cdr_boundaries_light=cdr_boundaries_light,
#             cdr_boundaries_heavy=cdr_boundaries_heavy,
#             embed_dim=576,
#             antigen_embed_dim=480
#         ).to(device)
#         model.load_state_dict(torch.load(model_path, map_location=device))
#         metrics = evaluate_model_on_dataset(model, external_loader, device, threshold=0.6)
#         print(f"Fold {i + 1} ({model_path}):")
#         for k, v in metrics.items():
#             print(f"  {k}: {v:.4f}")
#         score = min(metrics['AUROC'], metrics['F1'])
#         if score > best_score:
#             best_score = score
#             best_model_path = model_path
#             best_metrics = metrics
#     print(f"\n=== Best Model for This Test Dataset: {best_model_path} ===")
#     for k, v in best_metrics.items():
#         print(f"{k}: {v:.4f}")

# #这是对于有标签的数据进行评估的脚本
# import torch
# from torch.utils.data import DataLoader, Dataset
# from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
# import numpy as np
# import gpytorch
# from TransGP import AntigenAntibodyAffinityModel  # 替换为你的模型

# # --------- 你之前的动态填充函数 ---------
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

# # --------- 数据集类 ---------
# class AbAgDataset(Dataset):
#     def __init__(self, data_path):
#         full_data = torch.load(data_path)
#         self.data = full_data
#     def __len__(self):
#         return len(self.data['label'])
#     def __getitem__(self, idx):
#         return {k: self.data[k][idx] for k in self.data}

# # --------- CDR方案定义（保持一致） ----------
# def getCDRPos(_loop, cdr_scheme='chothia'):
#     CDRS={
#         'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
#         'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#         'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F','95G', '95H', '95I', '95J', '96', '97'],
#         'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32'],
#         'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M','52N', '52O', '53', '54', '55', '56'],
#         'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102']
#     }
#     return CDRS[_loop]

# # --------- 计算ECE指标 ---------
# def compute_ece(probs, labels, n_bins=15):
#     device = probs.device
#     bin_bdry = torch.linspace(0,1,n_bins+1, device=device)
#     ece = 0.0
#     for lower, upper in zip(bin_bdry[:-1], bin_bdry[1:]):
#         in_bin = (probs > lower) & (probs <= upper)
#         prop_in_bin = in_bin.float().mean()
#         if prop_in_bin.item()>0:
#             acc_in_bin = labels[in_bin].float().mean()
#             conf_in_bin = probs[in_bin].mean()
#             ece += torch.abs(conf_in_bin - acc_in_bin) * prop_in_bin
#     return ece.item()

# # --------- 计算RUCE指标 ---------
# def compute_ruc_e(pred_prob, true_labels, n_bins=10):
#     pred_prob, true_labels = np.array(pred_prob), np.array(true_labels)
#     bins = np.linspace(0,1,n_bins+1)
#     ruce = 0.0
#     for i in range(n_bins):
#         low, high = bins[i], bins[i+1]
#         in_bin = (pred_prob >= low) & (pred_prob < high)
#         n_in_bin = np.sum(in_bin)
#         if n_in_bin==0:
#             continue
#         avg_conf = np.mean(pred_prob[in_bin])
#         acc = np.mean(true_labels[in_bin])
#         ruce += np.abs(acc - avg_conf) * n_in_bin
#     return ruce / len(true_labels)

# # --------- 评估一个模型效果 ---------
# @torch.no_grad()
# def evaluate_model(model, dataloader, device, threshold=0.6):
#     model.eval()
#     probs, targets = [], []
#     with gpytorch.settings.fast_pred_var():
#         for batch in dataloader:
#             inputs = {k: v.to(device) for k,v in batch.items() if k != 'label'}
#             targets_batch = batch['label'].float().to(device)
#             targets.append(targets_batch.cpu())
#             out = model(**inputs)
#             probs.append(out["prob"].cpu())
#     probs = torch.cat(probs)
#     targets = torch.cat(targets)
#     y_true = targets.numpy()
#     y_prob = probs.numpy()
#     y_pred = (y_prob>threshold).astype(int)
#     metrics = {
#         'AUROC': roc_auc_score(y_true, y_prob),
#         'Accuracy': accuracy_score(y_true, y_pred),
#         'Precision': precision_score(y_true, y_pred, zero_division=0),
#         'Recall': recall_score(y_true, y_pred, zero_division=0),
#         'F1': f1_score(y_true, y_pred, zero_division=0),
#         'ECE': compute_ece(probs, targets),
#         'RUCE': compute_ruc_e(y_prob, y_true, n_bins=10)
#     }
#     return metrics

# # --------- 你脚本入口 —— 评估多模型，选择“指标优越”模型 ----------
# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model_paths = [f"best_fold{i+1}_modelxin.pth" for i in range(5)]
#     external_data_path = "/tmp/AbAg/data/skempi.pt"  # 替换为你的新数据路径

#     # 装载数据
#     dataset = AbAgDataset(external_data_path)
#     max_lengths = {
#         'light': dataset.data['light'].shape[1],
#         'heavy': dataset.data['heavy'].shape[1],
#         'antigen': dataset.data['antigen'].shape[1]
#     }
#     def collate_fn(batch): return dynamic_pad_collate(batch, max_lengths)
#     loader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)

#     # 预定义最佳指标变量（初始极端）
#     best_metrics = {
#         'ECE': float('inf'),  # 小才好
#         'Precision': -1,
#         'AUROC': -1,
#         'Recall': -1,
#         'F1': -1
#     }
#     best_model_path = None

#     print("\n===模型在此新集上的评估（指标越大越好，ECE越小越优）===\n")
#     for i, path in enumerate(model_paths, start=1):
#         model = AntigenAntibodyAffinityModel(
#             cdr_boundaries_light=[getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')],
#             cdr_boundaries_heavy=[getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')],
#             embed_dim=576,
#             antigen_embed_dim=480
#         ).to(device)
#         model.load_state_dict(torch.load(path, map_location=device))
#         metrics = evaluate_model(model, loader, device, threshold=0.6)
#         print(f"模型{i} ({path}):")
#         for k, v in metrics.items():
#             print(f"  {k}: {v:.4f}")
#         # 按指标优先级排序（先ECE越小优越，再Precision越高，等等）
#         def score_func(metrics):
#             return (
#                 -metrics['ECE'],         # 越小越好
#                 metrics['Precision'],    # 越大越好
#                 metrics['AUROC'],        #
#                 metrics['Recall'],       #
#                 metrics['F1']             # 最后F1
#             )
#         # 比较并选出“优越模型”
#         if score_func(metrics) > score_func(best_metrics):
#             best_metrics = metrics
#             best_model_path = path

#     print(f"\n*** 最佳模型路径: {best_model_path} ***")
#     for k, v in best_metrics.items():
#         print(f"{k}: {v:.4f}")

#这是针对无标签数据进行评估的脚本

# import torch
# from torch.utils.data import DataLoader, Dataset
# import pandas as pd
# import numpy as np
# import gpytorch
# from tqdm import tqdm
# import os
# from TransGP import AntigenAntibodyAffinityModel 

# # === CDR序号获取函数 ===
# def getCDRPos(_loop, cdr_scheme='chothia'):
#     CDRS = {
#         'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
#         'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#         'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '95G', '95H', '95I', '95J', '96', '97'],
#         'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32'],
#         'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M', '52N', '52O', '53', '54', '55', '56'],
#         'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#     }
#     return CDRS[_loop]

# # ------------------ 动态padding函数 ------------------
# def dynamic_pad_collate(batch, max_lengths):
#     padded_batch = {'light': [], 'heavy': [], 'antigen': []}
#     for item in batch:
#         for key in ['light', 'heavy', 'antigen']:
#             seq = item[key]
#             padded = torch.zeros((max_lengths[key], seq.shape[-1]))
#             padded[:min(seq.shape[0], max_lengths[key])] = seq[:max_lengths[key]]
#             padded_batch[key].append(padded)
#     return {
#         'light': torch.stack(padded_batch['light']),
#         'heavy': torch.stack(padded_batch['heavy']),
#         'antigen': torch.stack(padded_batch['antigen'])
#     }

# # ------------------ 自定义无标签数据集 ------------------
# class UnlabeledAbAgDataset(Dataset):
#     def __init__(self, data_path):
#         self.data = torch.load(data_path)
#         # 确保数据格式正确
#         assert all(k in self.data for k in ['light', 'heavy', 'antigen']), "数据格式不正确，需要包含light/heavy/antigen"
        
#     def __len__(self):
#         return len(self.data['light'])
    
#     def __getitem__(self, idx):
#         return {
#             'light': self.data['light'][idx],
#             'heavy': self.data['heavy'][idx],
#             'antigen': self.data['antigen'][idx]
#         }

# # ------------------ 增强的预测函数 ------------------
# def predict_with_uncertainty(model, dataloader, device, num_samples=100):
#     model.eval()
#     all_probs, all_vars, all_epistemic = [], [], []
    
#     with torch.no_grad():
#         for batch in tqdm(dataloader, desc="预测中"):
#             inputs = {k: v.to(device) for k, v in batch.items()}
#             batch_size = inputs['light'].size(0)  # 获取当前batch的实际大小
            
#             # 基础预测
#             outputs = model(**inputs)
#             probs = outputs["prob"].cpu().numpy().flatten()
#             all_probs.append(probs)
            
#             # GP不确定性 (aleatoric uncertainty)
#             try:
#                 latent_dist = outputs["latent"]
#                 if isinstance(latent_dist, gpytorch.distributions.MultivariateNormal):
#                     vars = latent_dist.variance.cpu().numpy().flatten()
#                 else:
#                     vars = latent_dist.covariance_matrix.diag().cpu().numpy().flatten()
#                 # 确保与batch大小一致
#                 if len(vars) != len(probs):
#                     vars = np.repeat(vars.mean(), len(probs))  # 使用平均值填充
#                 all_vars.append(vars)
#             except Exception as e:
#                 print(f"警告: 无法获取GP方差: {str(e)}")
#                 all_vars.append(np.zeros_like(probs))
            
#             # 蒙特卡洛采样估计epistemic uncertainty
#             mc_probs = []
#             with gpytorch.settings.num_likelihood_samples(num_samples):
#                 for _ in range(num_samples):
#                     outputs = model(**inputs)
#                     mc_probs.append(outputs["prob"].cpu().numpy())
#             mc_probs = np.stack(mc_probs)
#             epistemic = np.var(mc_probs, axis=0).flatten()
            
#             # 确保与batch大小一致
#             if len(epistemic) != len(probs):
#                 epistemic = np.repeat(epistemic.mean(), len(probs))
            
#             all_epistemic.append(epistemic)
    
#     # 合并所有batch结果
#     probs = np.concatenate(all_probs)
#     aleatoric = np.concatenate(all_vars)
#     epistemic = np.concatenate(all_epistemic)
    
#     # 最终形状检查
#     assert len(probs) == len(aleatoric) == len(epistemic), "形状仍然不匹配"
    
#     total_uncertainty = aleatoric + epistemic
    
#     return {
#         'probabilities': probs,
#         'aleatoric_uncertainty': aleatoric,
#         'epistemic_uncertainty': epistemic,
#         'total_uncertainty': total_uncertainty
#     }

# # ------------------ 多模型集成预测 ------------------
# def ensemble_predict(model_paths, dataloader, device):
#     """
#     多模型集成预测，返回:
#     - 平均概率
#     - 模型间方差(离散度)
#     - 各模型不确定性指标
#     """
#     all_results = []
#     model_predictions = []
    
#     for i, path in enumerate(model_paths, 1):
#         print(f"\n加载模型 {i}/{len(model_paths)}: {os.path.basename(path)}")
        
#         # 初始化模型
#         model = AntigenAntibodyAffinityModel(
#             cdr_boundaries_light=[getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')],
#             cdr_boundaries_heavy=[getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')],
#             embed_dim=576,
#             antigen_embed_dim=480
#         ).to(device)
        
#         # 加载模型权重
#         try:
#             model.load_state_dict(torch.load(path, map_location=device))
#             print("模型加载成功")
#         except Exception as e:
#             print(f"错误: 无法加载模型 {path}: {str(e)}")
#             continue
        
#         # 进行预测
#         results = predict_with_uncertainty(model, dataloader, device)
#         all_results.append(results)
#         model_predictions.append(results['probabilities'])
    
#     # 计算集成结果
#     if not model_predictions:
#         raise ValueError("没有可用的模型预测结果")
    
#     model_predictions = np.stack(model_predictions)
#     mean_probs = np.mean(model_predictions, axis=0)
#     disagreement = np.var(model_predictions, axis=0)  # 模型间差异
    
#     # 收集各模型的不确定性指标
#     uncertainties = {
#         'mean_probability': mean_probs,
#         'model_disagreement': disagreement,
#         'aleatoric_mean': np.mean([r['aleatoric_uncertainty'] for r in all_results], axis=0),
#         'epistemic_mean': np.mean([r['epistemic_uncertainty'] for r in all_results], axis=0),
#         'total_uncertainty_mean': np.mean([r['total_uncertainty'] for r in all_results], axis=0),
#         'individual_predictions': model_predictions,
#         'individual_uncertainties': all_results
#     }
    
#     return uncertainties

# # ------------------ 主执行函数 ------------------
# def main():
#     # 配置
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"使用设备: {device}")
    
#     # 模型路径 (替换为实际路径)
#     model_paths = [
#         "best_fold1_modelxin.pth",
#         "best_fold2_modelxin.pth",
#         "best_fold3_modelxin.pth",
#         "best_fold4_modelxin.pth",
#         "best_fold5_modelxin.pth"
#     ]
    
#     # 检查模型文件是否存在
#     model_paths = [p for p in model_paths if os.path.exists(p)]
#     if not model_paths:
#         raise FileNotFoundError("没有找到任何模型文件")
#     print(f"找到 {len(model_paths)} 个模型文件")
    
#     # 加载无标签数据 (替换为实际路径)
#     test_data_path = "/tmp/AbAg/data/testdata.pt"
#     if not os.path.exists(test_data_path):
#         raise FileNotFoundError(f"测试数据文件不存在: {test_data_path}")
    
#     print("\n加载测试数据...")
#     dataset = UnlabeledAbAgDataset(test_data_path)
    
#     # 计算max_lengths (应与训练时一致)
#     max_lengths = {
#         'light': dataset.data['light'].shape[1],
#         'heavy': dataset.data['heavy'].shape[1],
#         'antigen': dataset.data['antigen'].shape[1]
#     }
    
#     # 创建DataLoader
#     collate_fn = lambda batch: dynamic_pad_collate(batch, max_lengths)
#     loader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn, shuffle=False)
    
#     # 进行集成预测
#     print("\n开始集成预测...")
#     ensemble_results = ensemble_predict(model_paths, loader, device)
    
#     # 保存结果
#     output_df = pd.DataFrame({
#         '样本ID': range(len(ensemble_results['mean_probability'])),
#         '平均概率': ensemble_results['mean_probability'],
#         '模型间差异': ensemble_results['model_disagreement'],
#         '认知不确定性': ensemble_results['epistemic_mean'],
#         '随机不确定性': ensemble_results['aleatoric_mean'],
#         '总不确定性': ensemble_results['total_uncertainty_mean']
#     })
    
#     # 添加每个模型的预测结果
#     for i, preds in enumerate(ensemble_results['individual_predictions'], 1):
#         output_df[f'模型{i}_预测'] = preds
    
#     # 保存到CSV
#     output_file = "ensemble_predictions_with_uncertainty.csv"
#     output_df.to_csv(output_file, index=False)
#     print(f"\n预测结果已保存到: {output_file}")
    
#     # 打印统计信息
#     print("\n预测结果统计:")
#     print(output_df.describe())
    
#     # 识别高不确定性样本
#     high_uncertainty = output_df[output_df['总不确定性'] > np.percentile(output_df['总不确定性'], 90)]
#     print(f"\n高不确定性样本(前10%): {len(high_uncertainty)}个")
#     print(high_uncertainty.head())

# if __name__ == "__main__":
#     main()

import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import gpytorch
from tqdm import tqdm
import os
from TransGP import EnhancedAntigenAntibodyModel  # 替换为您的模型定义

# === CDR位置定义 ===
def getCDRPos(_loop, cdr_scheme='chothia'):
    CDRS = {
        'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F', '30G', '30H', '30I', '31', '32', '33', '34'],
        'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
        'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F', '95G', '95H', '95I', '95J', '96', '97'],
        'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H', '31I', '31J', '32'],
        'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M', '52N', '52O', '53', '54', '55', '56'],
        'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D', '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P', '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
    }
    return CDRS[_loop]

# === 动态填充函数 ===
def dynamic_pad_collate(batch, max_lengths):
    padded_batch = {'light': [], 'heavy': [], 'antigen': []}
    for item in batch:
        for key in ['light', 'heavy', 'antigen']:
            seq = item[key]
            padded = torch.zeros((max_lengths[key], seq.shape[-1]))
            padded[:min(seq.shape[0], max_lengths[key])] = seq[:max_lengths[key]]
            padded_batch[key].append(padded)
    return {
        'light': torch.stack(padded_batch['light']),
        'heavy': torch.stack(padded_batch['heavy']),
        'antigen': torch.stack(padded_batch['antigen'])
    }

# === 无标签数据集类 ===
class UnlabeledAbAgDataset(Dataset):
    def __init__(self, data_path):
        self.data = torch.load(data_path)
        assert all(k in self.data for k in ['light', 'heavy', 'antigen']), "数据必须包含light/heavy/antigen"
    
    def __len__(self):
        return len(self.data['light'])
    
    def __getitem__(self, idx):
        return {
            'light': self.data['light'][idx],
            'heavy': self.data['heavy'][idx],
            'antigen': self.data['antigen'][idx]
        }

# === 改进的不确定性预测器 ===
class UncertaintyPredictor:
    def __init__(self, model_paths, device, num_mc_samples=100):
        self.models = []
        self.device = device
        self.num_mc_samples = num_mc_samples
        
        # 加载所有模型
        for path in model_paths:
            if not os.path.exists(path):
                print(f"警告: 模型文件 {path} 不存在，已跳过")
                continue
                
            model = EnhancedAntigenAntibodyModel(
                cdr_light=[getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')],
                cdr_heavy=[getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')],
                embed_dim=576,
                antigen_embed_dim=480
            ).to(device)
            
            try:
                model.load_state_dict(torch.load(path, map_location=device))
                self.models.append(model)
                print(f"成功加载模型: {os.path.basename(path)}")
            except Exception as e:
                print(f"错误: 加载模型 {path} 失败: {str(e)}")
        
        if not self.models:
            raise ValueError("没有可用的模型加载成功")
    
    def predict(self, dataloader):
        """执行预测并计算不确定性"""
        all_results = {
            'probs': [],
            'aleatoric': [],
            'epistemic': [],
            'model_probs': []
        }
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="预测中"):
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                batch_size = inputs['light'].size(0)
                
                batch_probs = []
                batch_aleatoric = []
                batch_epistemic = []
                
                for model in self.models:
                    # 基础预测
                    outputs = model(**inputs)
                    prob = outputs["prob"].cpu().numpy().flatten()
                    batch_probs.append(prob)
                    
                    # Aleatoric不确定性 (GP方差)
                    try:
                        latent_dist = outputs["latent"]
                        if isinstance(latent_dist, gpytorch.distributions.MultivariateNormal):
                            aleatoric = latent_dist.variance.cpu().numpy().flatten()
                        else:
                            aleatoric = latent_dist.covariance_matrix.diag().cpu().numpy().flatten()
                        
                        if len(aleatoric) != batch_size:
                            aleatoric = np.repeat(aleatoric.mean(), batch_size)
                    except Exception as e:
                        print(f"警告: 计算GP方差失败: {str(e)}")
                        aleatoric = np.zeros(batch_size)
                    
                    # Epistemic不确定性 (蒙特卡洛采样)
                    mc_probs = []
                    with gpytorch.settings.num_likelihood_samples(self.num_mc_samples):
                        for _ in range(self.num_mc_samples):
                            outputs = model(**inputs)
                            mc_probs.append(outputs["prob"].cpu().numpy())
                    
                    epistemic = np.var(mc_probs, axis=0).flatten()
                    if len(epistemic) != batch_size:
                        epistemic = np.repeat(epistemic.mean(), batch_size)
                    
                    batch_aleatoric.append(aleatoric)
                    batch_epistemic.append(epistemic)
                
                # 聚合当前batch的结果
                all_results['probs'].append(np.mean(batch_probs, axis=0))
                all_results['aleatoric'].append(np.mean(batch_aleatoric, axis=0))
                all_results['epistemic'].append(np.mean(batch_epistemic, axis=0))
                all_results['model_probs'].append(np.stack(batch_probs))
        
        # 合并所有batch的结果
        for key in all_results:
            if key == 'model_probs':
                all_results[key] = np.concatenate(all_results[key], axis=1)
            else:
                all_results[key] = np.concatenate(all_results[key])
        
        # 计算模型间差异
        if len(self.models) > 1:
            model_disagreement = np.var(all_results['model_probs'], axis=0)
        else:
            model_disagreement = None
        
        return {
            'mean_probability': all_results['probs'],
            'aleatoric_uncertainty': all_results['aleatoric'],
            'epistemic_uncertainty': all_results['epistemic'],
            'total_uncertainty': all_results['aleatoric'] + all_results['epistemic'],
            'model_disagreement': model_disagreement
        }
    
    def analyze_results(self, predictions):
        """分析预测结果并识别高风险样本"""
        df = pd.DataFrame({
            'SampleID': range(len(predictions['mean_probability'])),
            'Probability': predictions['mean_probability'],
            'Aleatoric_Uncertainty': predictions['aleatoric_uncertainty'],
            'Epistemic_Uncertainty': predictions['epistemic_uncertainty'],
            'Total_Uncertainty': predictions['total_uncertainty']
        })
        
        if predictions['model_disagreement'] is not None:
            df['Model_Disagreement'] = predictions['model_disagreement']
        
        # 计算风险评分 (综合考虑不确定性和概率置信度)
        df['Risk_Score'] = df['Total_Uncertainty'] * (1 - 2 * np.abs(df['Probability'] - 0.5))
        
        # 识别高风险样本 (总不确定性和风险评分前10%)
        high_uncertainty = df[df['Total_Uncertainty'] > df['Total_Uncertainty'].quantile(0.9)]
        high_risk = df[df['Risk_Score'] > df['Risk_Score'].quantile(0.9)]
        
        return df, high_uncertainty, high_risk

# === 主函数 ===
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 配置模型路径
    model_paths = "/tmp/AbAg/best_fold4_model.pth"
    
    # 检查模型文件是否存在
    model_paths = [p for p in model_paths if os.path.exists(p)]
    if not model_paths:
        raise FileNotFoundError("没有找到任何模型文件")
    print(f"找到 {len(model_paths)} 个模型文件")
    
    # 加载无标签数据
    test_data_path = "/tmp/AbAg/data/sabdab.pt"
    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"测试数据文件不存在: {test_data_path}")
    
    print("\n加载测试数据...")
    dataset = UnlabeledAbAgDataset(test_data_path)
    
    # 计算max_lengths (应与训练时一致)
    max_lengths = {
        'light': dataset.data['light'].shape[1],
        'heavy': dataset.data['heavy'].shape[1],
        'antigen': dataset.data['antigen'].shape[1]
    }
    
    # 创建DataLoader
    collate_fn = lambda batch: dynamic_pad_collate(batch, max_lengths)
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn, shuffle=False)
    
    # 初始化预测器
    print("\n初始化不确定性预测器...")
    predictor = UncertaintyPredictor(model_paths, device)
    
    # 执行预测
    print("\n开始预测...")
    predictions = predictor.predict(loader)
    
    # 分析结果
    print("\n分析预测结果...")
    results_df, high_uncertainty, high_risk = predictor.analyze_results(predictions)
    
    # 保存结果
    output_file = "uncertainty_predictions.csv"
    results_df.to_csv(output_file, index=False)
    high_uncertainty.to_csv("high_uncertainty_samples.csv", index=False)
    high_risk.to_csv("high_risk_samples.csv", index=False)
    
    # 打印统计信息
    print(f"\n预测结果已保存到: {output_file}")
    print("\n不确定性统计:")
    print(results_df[['Total_Uncertainty', 'Probability']].describe())
    
    print(f"\n发现高不确定性样本: {len(high_uncertainty)} 个")
    print(f"发现高风险样本: {len(high_risk)} 个")
    
    print("\n建议后续步骤:")
    print("1. 检查 high_uncertainty_samples.csv 中的高不确定性样本")
    print("2. 优先验证 high_risk_samples.csv 中的高风险样本")
    print("3. 结合其他生物物理指标进行综合分析")

if __name__ == "__main__":
    main()



