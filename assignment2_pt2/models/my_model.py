"""
MyModel model.  (c) 2021 Georgia Tech

Copyright 2021, Georgia Institute of Technology (Georgia Tech)
Atlanta, Georgia 30332
All Rights Reserved

Template code for CS 7643 Deep Learning

Georgia Tech asserts copyright ownership of this template and all derivative
works, including solutions to the projects assigned in this course. Students
and other users of this template code are advised not to share it with others
or to make it available on publicly viewable websites including repositories
such as Github, Bitbucket, and Gitlab.  This copyright statement should
not be removed or edited.

Sharing solutions with current or future students of CS 7643 Deep Learning is
prohibited and subject to being investigated as a GT honor code violation.

-----do not edit anything above this line---
"""

import torch
import torch.nn as nn

def hello_do_you_copy():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Roger that from my_model.py!")

class MyModel(nn.Module):
    def __init__(self):
        #super(MyModel, self).__init__()
        super().__init__()
        #############################################################################
        # TODO: Initialize the network weights                                      #
        #############################################################################

        # self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        # self.bn1 = nn.BatchNorm2d(64)
        # self.pool = nn.MaxPool2d(2, 2)  # taking out for extra conv layer change
        # self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        # self.bn2 = nn.BatchNorm2d(128)
        # self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        # self.bn3 = nn.BatchNorm2d(256)
        # self.conv3 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        # self.bn3 = nn.BatchNorm2d(512)
        
        # self.fc1 = nn.Linear(256 * 8 * 8, 512)  # taking out for extra conv layer change
        # self.fc2 = nn.Linear(512, 10) # taking out for extra conv layer change

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(512 * 2 * 2, 512)  
        self.fc2 = nn.Linear(512, 10)
        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

    def forward(self, x):
        outs = None
        #############################################################################
        # TODO: Implement forward pass of the network                               #
        #############################################################################
        # x = torch.nn.functional.relu(self.bn1(self.conv1(x)))
        # x = self.pool(x)
        # x = torch.nn.functional.relu(self.bn2(self.conv2(x)))
        # x = self.pool(x)
        
        # #print("Shape before flatten:", x.shape)
        # x = torch.nn.functional.relu(self.bn3(self.conv3(x)))
        # x = self.pool(x)
        # x = torch.nn.functional.relu(self.bn4(self.conv4(x)))
        # x = x.view(-1, 512 * 8 * 8)
        # #x = x.view(-1, 256 * 8 * 8)
        # x = torch.nn.functional.relu(self.fc1(x))
        # x = self.fc2(x)

        x = torch.nn.functional.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = torch.nn.functional.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = torch.nn.functional.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = torch.nn.functional.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)

        x = x.view(-1, 512 * 2 * 2)  # Adjusted view to match output dimensions
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.fc2(x)
        outs = x
        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        return outs
