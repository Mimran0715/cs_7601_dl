import random

""" 			  		 			     			  	   		   	  			  	
Seq2Seq model.  (c) 2021 Georgia Tech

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
import torch.optim as optim


# import custom models
DEBUG = False

class Seq2Seq(nn.Module):
    """ The Sequence to Sequence model.
        You will need to complete the init function and the forward function.
    """

    def __init__(self, encoder, decoder, device, attention=False):
        super(Seq2Seq, self).__init__()
        self.device = device
        self.attention=attention  #if True attention is implemented
        #############################################################################
        # TODO:                                                                     #
        #    Initialize the Seq2Seq model. You should use .to(device) to make sure  #
        #    that the models are on the same device (CPU/GPU). This should take no  #
        #    more than 2 lines of code.                                             #
        #############################################################################
        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)
        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

    def forward(self, source, out_seq_len=None):
        """ The forward pass of the Seq2Seq model.
            Args:
                source (tensor): sequences in source language of shape (batch_size, seq_len)
                out_seq_len (int): the maximum length of the output sequence. If None, the length is determined by the input sequences.
        """

        batch_size = source.shape[0]
        if out_seq_len is None:
            seq_len = source.shape[1]
        #############################################################################
        # TODO:                                                                     #
        #   Implement the forward pass of the Seq2Seq model. Please refer to the    #
        #   following steps:                                                        #
        #       1) Get the last hidden representation from the encoder. Use it as   #
        #          the first hidden state of the decoder                            #
        #       2) The first input for the decoder should be the <sos> token, which #
        #          is the first in the source sequence.                             #
        #       3) Feed this first input and hidden state into the decoder          #  
        #          one step at a time in the sequence, adding the output to the     #
        #          final outputs.                                                   #
        #       4) Update the input and hidden being fed into the decoder           #
        #          at each time step. The decoder output at the previous time step  # 
        #          will have to be manipulated before being fed in as the decoder   #
        #          input at the next time step.                                     #
        #############################################################################

        #outputs = None      #remove this line when you start implementing your code
        # initially set outputs as a tensor of zeros with dimensions (batch_size, seq_len, decoder_output_size)
        
        if DEBUG:
            print("Seq2Seq - Forward - Batch size: ", batch_size)
            print("Seq2Seq - Forward - Seq Len: ", seq_len)


        decoder_output_size = self.decoder.output_size
        
        if DEBUG: 
            print("Seq2Seq Forward Func: Decoder Output Size ", decoder_output_size)
            print("Seq2Seq Forward Func: Batch: ", batch_size)
            print("Seq2Seq Forward Func: Seq Len: ", seq_len)
        
        outputs = torch.zeros(batch_size, seq_len, decoder_output_size).to(self.device)
        encoder_outputs, hidden = self.encoder(source)
        input = source[:, 0].unsqueeze(1)  

        if DEBUG: 
            print("Seq2Seq Forward Func: Input size: ", input.shape)

        for t in range(seq_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs, self.attention)
            outputs[:, t, :] = output
            input = output.max(1)[1].unsqueeze(1)

        if DEBUG: 
            print(f"Seq2Seq - Forward - Output Shape: {output.shape}, Hidden Shape: {hidden[0].shape if isinstance(hidden, tuple) else hidden.shape}")

        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        return outputs
