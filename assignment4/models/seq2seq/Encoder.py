"""
S2S Encoder model.  (c) 2021 Georgia Tech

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

import random

import torch
import torch.nn as nn
import torch.optim as optim

DEBUG = False

class Encoder(nn.Module):
    """ The Encoder module of the Seq2Seq model 
        You will need to complete the init function and the forward function.
    """

    def __init__(self, input_size, emb_size, encoder_hidden_size, decoder_hidden_size, dropout=0.2, model_type="RNN"):
        super(Encoder, self).__init__()

        self.input_size = input_size
        self.emb_size = emb_size
        self.encoder_hidden_size = encoder_hidden_size
        self.decoder_hidden_size = decoder_hidden_size
        self.model_type = model_type
        #############################################################################
        # TODO:                                                                     #
        #    Initialize the following layers of the encoder in this order!:         #
        #       1) An embedding layer                                               #
        #       2) A recurrent layer, this part is controlled by the "model_type"   #
        #          argument. You need to support the following type(in string):     #
        #          "RNN" and "LSTM".                                                #
        #       3) Linear layers with ReLU activation in between to get the         #
        #          hidden states of the Encoder(namely, Linear - ReLU - Linear).   #
        #          The size of the output of the first linear layer is the same as  #
        #          its input size.                                                  #
        #          HINT: the size of the output of the second linear layer must     #
        #          satisfy certain constraint relevant to the decoder.              #
        #       4) A dropout layer                                                  #
        #                                                                           #
        # NOTE: Use nn.RNN and nn.LSTM instead of the naive implementation          #
        #############################################################################

        if DEBUG:
            print("Beginning DEBUG LOOK HERE")
            print("Encoder - Init - Input size: ", self.input_size)
            print("Encoder - Init - Embedding size: ", self.emb_size)
            print("Encoder - Init - Encoder Hidden size: ", self.encoder_hidden_size)
            print("Encoder - Init - Decoder hidden size: ", self.decoder_hidden_size)
            print("Encoder - Init - model type: ", self.model_type)
            print()


        self.embedding = nn.Embedding(self.input_size, self.emb_size)

        if model_type == 'RNN':
            self.rnn = nn.RNN(self.emb_size, self.encoder_hidden_size, batch_first=True)
        elif model_type == 'LSTM':
            self.rnn = nn.LSTM(self.emb_size, self.encoder_hidden_size, batch_first=True)
        else:
            raise ValueError("Unsupported model type. Use 'RNN' or 'LSTM'")

        self.fc1 = nn.Linear(self.encoder_hidden_size, self.encoder_hidden_size)
        self.fc2 = nn.Linear(self.encoder_hidden_size, self.decoder_hidden_size)
        self.dropout = nn.Dropout(dropout)


        if DEBUG:
            print("Beginning DEBUG LOOK HERE")
            print("Encoder - Init - Input size: ", self.input_size)
            print("Encoder - Init - Embedding size: ", self.emb_size)
            print("Encoder - Init - Encoder Hidden size: ", self.encoder_hidden_size)
            print("Encoder - Init - Decoder hidden size: ", self.decoder_hidden_size)
            print("Encoder - Init - model type: ", self.model_type)
            print()

        # if DEBUG:
        #     print("Encoder - Init - Input size: ", self.embedding)
        #     print("Encoder - Init - Embedding size: ", self.embedding)
        #     print("Encoder - Init - Encoder Hidden size: ", self.embedding)
        #     print("Encoder - Init - Decoder hidden size: ", self.embedding)
        #     print("Encoder - Init - model type: ", self.model_type)
        #     print()

        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

    def forward(self, input):
        """ The forward pass of the encoder
            Args:
                input (tensor): the encoded sequences of shape (batch_size, seq_len)

            Returns:
                output (tensor): the output of the Encoder;
                hidden (tensor): the state coming out of the last hidden unit
        """

        #############################################################################
        # TODO: Implement the forward pass of the encoder.                          #
        #       Apply the dropout to the embedding layer before you apply the       #
        #       recurrent layer                                                     #
        #       Apply tanh activation to the hidden tensor before returning it      #
        #############################################################################

        #output, hidden = None, None     #remove this line when you start implementing your code

        if DEBUG:
            print("Encoder Forward embedding size ", self.embedding, )
            print("Encoder - Forward - Input size: ", input.shape)
            #print("Encoder - Forward - Embedded size: ", embedded.shape)
            #print(f"Encoder - Forward - Output Shape: {output.shape}, Hidden Shape: {hidden[0].shape if isinstance(hidden, tuple) else hidden.shape}")

        embedded = self.dropout(self.embedding(input))
        output, hidden = self.rnn(embedded)
        
        if isinstance(hidden, tuple): 
            hidden_state, cell_state = hidden
            hidden_state = self.fc1(hidden_state)
            hidden_state = nn.functional.relu(hidden_state)
            hidden_state = self.fc2(hidden_state)
            hidden_state = torch.tanh(hidden_state)
            hidden = (hidden_state, cell_state)  
        else: 
            hidden = self.fc1(hidden)
            hidden = nn.functional.relu(hidden)
            hidden = self.fc2(hidden)
            hidden = torch.tanh(hidden)

        if DEBUG:
            print("Encoder - Forward - Embedded size: ", embedded.shape)
            print(f"Encoder - Forward - Output Shape: {output.shape}, Hidden Shape: {hidden[0].shape if isinstance(hidden, tuple) else hidden.shape}")


        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        # Do not apply any linear layers/Relu for the cell state when model_type is #
        # LSTM before returning it.                                                 #

        return output, hidden
