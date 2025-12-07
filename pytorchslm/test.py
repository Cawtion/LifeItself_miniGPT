import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from transformer_block import Block, MultiHeadAttention, FeedForward, Head




print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

corpus = [
    "hi there",
    "hey how are you",
    "pretty good just relaxing",
    "nice what are you doing today",
    "not much just taking it easy",
    "good morning",
    "morning how did you sleep",
    "i slept pretty well thanks",
    "hello",
    "hey what's going on",
    "just trying to stay productive",
    "same here got any plans",
    "maybe cooking something later",
    "what's your favorite food",
    "i like anything spicy",
    "same spicy food is great",
    "do you watch movies",
    "sometimes depends on my mood",
    "what kind of movies do you like",
    "i like sci fi and mysteries",
    "hey i need some advice",
    "sure what's up",
    "i feel stressed with work lately",
    "maybe try taking small breaks",
    "yeah i should do that",
    "where are you from",
    "i'm from a small town",
    "nice i'm from the city",
    "what music do you like",
    "i enjoy calm electronic music",
    "nice i like acoustic stuff",
    "are you busy right now",
    "not really what's up",
    "just wanted to chat for a bit",
    "always happy to chat",
    "what time is it for you",
    "it's almost noon here",
    "late afternoon for me",
    "time zones are weird",
    "i'm learning to code",
    "that's awesome what language",
    "python mostly it's fun",
    "i'm feeling bored",
    "try doing something creative",
    "like what",
    "maybe writing or drawing",
    "how's your day going",
    "pretty good can't complain",
    "mine's been hectic",
    "hope it gets better",
    "did you eat yet",
    "not yet what about you",
    "i had a small snack earlier",
    "can you help me decide something",
    "sure what is it",
    "should i stay up or sleep",
    "sleep is probably best",
    "i'm thinking about traveling",
    "where do you want to go",
    "somewhere quiet in nature",
    "that sounds relaxing",
    "hello again",
    "hey welcome back",
    "thanks just took a break",
    "breaks are important",
    "what are you listening to",
    "just some lofi music",
    "nice that's calming",
    "i need some motivation",
    "small steps help a lot",
    "true sometimes i forget that",
    "everyone forgets sometimes",
    "my internet is slow today",
    "that's annoying",
    "yeah everything takes forever",
    "do you like reading",
    "yeah i enjoy short stories",
    "me too short stories are great",
    "i'm learning a new skill",
    "oh what skill",
    "i'm practicing mindfulness",
    "nice that's really helpful",
]

corpus = [s + " <END>" for s in corpus]
text = " ".join(corpus)
print(text)

words = list(set(text.split()))
print(words)

vocab_size = len(words)
print("Vocab size:", vocab_size)

word2idx = {w:i for i, w in enumerate(words)}
print("word2idx : ", word2idx)

idx2word = {i: w for w, i in word2idx.items()}
print("idx2word : ", idx2word)

data = torch.tensor([word2idx[w] for w in text.split()], dtype=torch.long)
print("data : ", data)
words = list(set(text.split()))
print(words)

block_size = 30
embedding_dim = 128
n_heads = 2
n_layers = 2
lr = 1e-4
epochs = 1500

def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))  # 
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device)).unsqueeze(0)
        x = token_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits , targets)

        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx
    
model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

for step in range(epochs):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 300 == 0:
     print(f"Step {step}, Loss: {loss.item():.4f}")

    

    conversation_history = []

def chat_with_model(prompt, max_new_tokens=5):
    global conversation_history  # allow modifying the global variable
    
    model.eval()
    # Convert user input to indices
    prompt_idxs = [word2idx.get(w, 0) for w in prompt.split()]
    
    # Append user input to conversation history
    conversation_history.extend(prompt_idxs)
    
    # Keep only the last block_size tokens for context
    idx_tensor = torch.tensor([conversation_history[-(block_size*2)]], dtype=torch.long)
    
    # Generate new tokens
    generated_idxs = model.generate(idx_tensor, max_new_tokens=max_new_tokens)[0].tolist()
    
    # Append generated tokens to conversation history
    conversation_history.extend(generated_idxs)
    
    # Convert generated indices to words
    generated_words = [idx2word[idx] for idx in generated_idxs]
    
    # Return the response as a string
    return " ".join(generated_words)


import gradio as gr

# Initialize conversation history (already in your code, but safe to define here too)
conversation_history = []

# Function Gradio will call
def gradio_chat(user_input):
    return chat_with_model(user_input, max_new_tokens=20)

# Create Gradio interface
iface = gr.Interface(
    fn=gradio_chat,
    inputs=gr.Textbox(label="You:"),
    outputs=gr.Textbox(label="TinyGPT:"),
    title="LifeItself GPT",
    description="Chat with your TinyGPT model trained on a conversational corpus."
)

# Launch the chat
iface.launch()





