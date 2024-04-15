# loki-llm
Loki LLM - password cracking large language model


## Methodology
We should consider multiple password types
We'll use KEYs in the finetuning process to generate certain types of passwords.
IE: `<SPECIAL>`, `<ANUMERIC>`, `<ALPHA>`

We'll also try to use `<LEN>` keyboards for min/maxes on generation

These should cover the general landscape of passwords.

We'll track various data about passwords it the database for training intergration:
```
value (text) 
length (int) 
unq (int) 
embedding (vector [3072]) 
lower_case (int) 
upper_case (int) 
special_case (int) 
number_case (int) 
unq_lower_case (int) 
unq_upper_case (int) 
unq_special_case (int) 
unq_number_case (int)
```

### Step one
#### Run the configure option `AS SUDO!` - this sets the S3 bucket that we push automatically to.
`./configure.sh` (do chmod +x if you have to ~)
If you dont have access to this bucket then you're a sucker and idk why you're reading this. It assumes you have AWS CLI to have access to the AWS account. Uses a specific bucket name



## Trainig methodology
1) Train on every password ever
2) Train on "related to text" - ie: Alex Melluzzo and passwords like Al3X83. This will help overcome the 1000 context window
3) Train on SPECIAL KEYS - this will help train to develop certain type sof passwords




<br></br>

Important Notes:

<br></br>

`---` `---` `---` `---` `---` `---` 
### Batch (data samples at once)
Batch in Transformers refers to the number of sequences or text samples processed in parallel during training or inference. A batch might contain several sentences or paragraphs, depending on the model and task. Batch size is a key hyperparameter, influencing both the speed of training and the model's ability to generalize from training data. A larger batch size allows for more efficient use of hardware through parallel processing but requires more memory and can affect model performance and convergence dynamics.


### Time (context length)
Time, in the context of Transformers, is often referred to as Sequence Length. Transformers process input data (e.g., text) as sequences of tokens (words, characters, or subwords). The Sequence Length dimension represents the length of these sequences. Unlike RNNs and LSTMs, which process sequences step-by-step, Transformers handle the entire sequence at once, allowing them to efficiently capture dependencies across the whole sequence. However, this also means that Transformers require significant memory and computational resources, especially for long sequences, leading to the development of techniques and variants aimed at addressing these limitations (e.g., Efficient Transformers).


### Channel (embedding dimensions)
Channel in Transformers usually pertains to the embedding size or the dimensionality of the feature vectors representing each token in the sequence. When a word or subword token is input into a Transformer model, it is first converted into a dense vector of a fixed size. This size, or dimensionality, is what is referred to here as the Channel. It represents the "depth" of the input representation and is crucial for the model's ability to capture and represent complex patterns in the data. Each position in the sequence is represented by a vector of this fixed size, and the Transformer model processes these vectors through its self-attention and feed-forward layers.

`---` `---` `---` `---` `---` `---` 

### Context Example

`---` `---` `---` `---` `---` `---` 
Block Size:
Block Size refers to the maximum length of the input sequences the model can handle in one go. For text, it's the maximum number of tokens (words, characters, etc.) it can process. If our Transformer model has a Block Size of 5, it means it can handle sequences up to 5 tokens long. Our sentence ["The", "cat", "sat"] fits within this limit since it's only 3 tokens long.

Batch Size:
Batch Size is the number of sequences processed together in one batch. If we process our sentence ["The", "cat", "sat"] alongside another sentence, say ["A dog runs"], in parallel, and that's all we process at once, our Batch Size is 2.

Time (Sequence Length):
Time (Sequence Length) here would be the length of each sequence in terms of the number of tokens. Our example sentence ["The", "cat", "sat"] has a Sequence Length of 3. If we're also processing ["A dog runs"], which also has a Sequence Length of 3, both fit the model's consideration for sequential data processing.

Channel (Feature Dimension):
Channel (Feature Dimension), in the context of NLP and Transformers, refers to the size of the embeddings for each token. Assuming each word is represented as a 512-dimensional vector, the Channel size would be 512. This dimensionality doesn't change based on the input sentence; it's a property of how the model represents and processes each token.
Putting It All Together with an Example:
Imagine we're training a Transformer model to predict the next word in a sentence. We decide to use two sentences for training in one go, setting our Batch Size to 2.

Sentences:

"The cat sat."
"A dog runs."
Both are tokenized into words: ["The", "cat", "sat"] and ["A dog", "runs"].

Batch Size: 2 (two sequences are processed together).

Block Size: 5 (our model can handle sequences up to 5 tokens long, which is sufficient for our examples).

Time (Sequence Length): 3 for both sentences (each sentence consists of 3 tokens).

Channel (Feature Dimension): 512 (each token is represented by a 512-dimensional vector).
`---` `---` `---` `---` `---` `---` 