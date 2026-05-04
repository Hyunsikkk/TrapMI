from abc import ABCMeta, abstractmethod

import torch

class AbstractAttacker(metaclass = ABCMeta):
    def __init__(self, splitnn):
        self.splitnn = splitnn

    def fit(self):
        pass

    @abstractmethod
    def attack(self):
        pass

class Black_Box_Model_Inversion(AbstractAttacker):
    def __init__(self, splitnn, attacker_model, attacker_optimizer):
        super().__init__(splitnn)
        self.attacker_model = attacker_model
        self.attacker_optimizer = attacker_optimizer

    def fit(self, dataloader_for_attacker, epoch):
        for i in range(epoch):
            for data, _ in dataloader_for_attacker:
                self.attacker_optimizer.zero_grad()
                target_outputs = self.splitnn.client(data.cuda())
                attack_outputs = self.attacker_model(target_outputs).cuda()
                loss = ((data.cuda() - attack_outputs)**2).mean()
                loss.backward()
                self.attacker_optimizer.step()

            print(f"epoch {i}: reconstruction_loss {loss.item()}")

    def attack(self, dataloader_target):
        attack_results = []
        for data, _ in dataloader_target:
            target_outputs = self.splitnn.client(data.cuda())
            recreated_data = self.attacker_model(target_outputs).cuda()
            attack_results.append(recreated_data)

        return torch.cat(attack_results)
