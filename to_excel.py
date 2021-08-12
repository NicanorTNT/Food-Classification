import pathlib
import pandas as pd

pathOrigin = (pathlib.Path(__file__).parent.absolute())

names = ['Batch 8', 'Batch 16', 'Batch 32', 'Batch 64', 'Batch 128', 'SDG', 'Epochs 20']

for nameFile in names:
    print(nameFile)
    input_file_name = 'E:/Git/Food-Classification/Results/' + nameFile + '.txt'

    output = []

    f = open(input_file_name, "r")
    input_file = f.read().split("\n")
    f.close()

    elements = [
        ['Model', 'Epoch', 'Epoch Time', 'Train Loss', 'Train Acc @1', 'Train Acc @5', 'Valid Loss', 'Valid Acc @1',
         'Valid Acc @5', 'Test Loss', 'Test Acc @1', 'Test Acc @5']]

    Model = Epoch = Epoch_Time = Train_Loss = Train_Acc_1 = Train_Acc_5 = Valid_Loss = Valid_Acc_1 = Valid_Acc_5 = ''
    Test_Loss = Test_Acc_1 = Test_Acc_5 = ''

    save = False

    for row in input_file:
        print(row)

        if '!' in row:
            Model = int(row.split()[1])

        elif 'Epoch' in row:
            Epoch = int(row.split('Epoch: ')[1].split()[0])
            Epoch_Time = row.split('Epoch Time: ')[1]

        elif 'Train' in row:
            Train_Loss = float(row.split('Train Loss: ')[1].split()[0])
            Train_Acc_1 = row.split('Train Acc @1: ')[1].split('%')[0].replace(' ', '')
            Train_Acc_1 = float(Train_Acc_1) / 100
            Train_Acc_5 = row.split('Train Acc @5: ')[1].split('%')[0].replace(' ', '')
            Train_Acc_5 = float(Train_Acc_5) / 100

        elif 'Valid' in row:
            Valid_Loss = float(row.split('Valid Loss: ')[1].split()[0])
            Valid_Acc_1 = float(row.split('Valid Acc @1: ')[1].split('%')[0]) / 100
            Valid_Acc_5 = float(row.split('Valid Acc @5: ')[1].split('%')[0]) / 100
            save = True

        elif 'Test' in row:
            Test_Loss = float(row.split('Test Loss: ')[1].split()[0])
            Test_Acc_1 = float(row.split('Test Acc @1: ')[1].split('%')[0]) / 100
            Test_Acc_5 = float(row.split('Test Acc @5: ')[1].split('%')[0]) / 100
            elements.append(
                ['', '', '', '', '', '', '', '', '', Test_Loss, Test_Acc_1, Test_Acc_5])

        if save:
            elements.append([Model, Epoch, Epoch_Time, Train_Loss, Train_Acc_1, Train_Acc_5, Valid_Loss, Valid_Acc_1,
                             Valid_Acc_5, '', '', ''])
            save = False

    df = pd.DataFrame(elements)
    df.to_excel('./Results/' + nameFile + '.xlsx', header=False, index=False)
