import threading
import tkinter as tk
from tkinter import filedialog
import torch
import re
# Import ttkbootstrap for modern look instead of standard tkinter
import ttkbootstrap as ttk 
from ttkbootstrap.constants import * # Import constants like SUCCESS, DANGER
from transformers import LEDTokenizer, LEDForConditionalGeneration, BartTokenizer, BartForConditionalGeneration
from PyPDF2 import PdfReader

# --- Model and Device Configuration (NO CHANGES HERE) ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_NAME = "allenai/led-large-16384"
MAX_INPUT_LENGTH = 16384
CHUNK_OVERLAP = 512       

try:
    tokenizer = LEDTokenizer.from_pretrained(MODEL_NAME)
    model = LEDForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
    print(f"Model loaded: {MODEL_NAME} on {DEVICE.type}")
except Exception as e:
    print(f"Failed to load {MODEL_NAME}: {e}. Falling back to BART-Large-CNN.")
    MODEL_NAME = "facebook/bart-large-cnn"
    MAX_INPUT_LENGTH = 1024
    CHUNK_OVERLAP = 100
    tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
    model = BartForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)

GLOBAL_ATTENTION_MASK = [1] + [0] * (MAX_INPUT_LENGTH - 1)


# --- Core Logic Functions (NO CHANGES HERE) ---

def read_pdf(path):
    """Reads all text from a PDF file using PyPDF2."""
    # ... (function body remains the same) ...
    text = ""
    try:
        reader = PdfReader(path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        raise Exception(f"Failed to read PDF file: {e}")
    return text

def format_summary_to_points(summary_text):
    """
    Takes a paragraph summary and formats it into a hybrid structure: 
    Introduction Paragraph + Bulleted Key Points + Conclusion.
    """
    summary_text = summary_text.strip()
    
    sentences = re.split(r'(?<=[.!?])\s+', summary_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) < 3:
        return f"💡 Full Summary: {summary_text}"
        
    introduction = sentences[0]
    key_points = sentences[1:-1]
    conclusion = sentences[-1]
    
    output = []
    
    output.append("💡 **EXECUTIVE SUMMARY**:")
    output.append(introduction)
    output.append("\n") 
    
    output.append("✅ **KEY FINDINGS**:")
    for point in key_points:
        output.append(f"• {point}")
    output.append("\n")
    
    output.append("✨ **CONCLUSION**:")
    output.append(conclusion)
    
    return "\n".join(output)

def generate_summary(text, is_final_pass=False):
    """Generates a summary for a single text input (chunk or intermediate summary)."""
    # ... (function body remains the same, using global model/tokenizer) ...
    max_len = 1024 if is_final_pass else 512 
    min_len = 150 if is_final_pass else 60
    
    generation_kwargs = {
        "max_length": max_len,
        "min_length": min_len,
        "num_beams": 4, 
        "length_penalty": 2.0,
        "no_repeat_ngram_size": 3,
        "early_stopping": True
    }
    
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        max_length=MAX_INPUT_LENGTH
    ).to(DEVICE)

    attention_mask = inputs["attention_mask"]
    
    if 'led' in MODEL_NAME.lower() and attention_mask.size(1) == MAX_INPUT_LENGTH:
        global_attention_mask = torch.tensor(GLOBAL_ATTENTION_MASK).unsqueeze(0).to(DEVICE)
        
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            **generation_kwargs
        )
    else:
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=attention_mask,
            **generation_kwargs
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def recursive_summarize(full_text, output_box):
    """Recursively summarizes the text until a single final summary is produced."""
    # ... (function body remains the same, using global model/tokenizer) ...
    current_text = full_text
    pass_count = 0
    
    while True:
        pass_count += 1
        output_box.insert(tk.END, f"\n--- PASS {pass_count}: Chunking & Summarizing ---\n")
        output_box.update()
        
        full_tokens = tokenizer(current_text, truncation=False, return_tensors='pt')['input_ids'][0].tolist()
        
        if len(full_tokens) <= MAX_INPUT_LENGTH:
            output_box.insert(tk.END, "Text fits model context. Generating final summary...\n")
            return generate_summary(current_text, is_final_pass=True)

        chunks = []
        start_index = 0
        while start_index < len(full_tokens):
            end_index = min(start_index + MAX_INPUT_LENGTH, len(full_tokens))
            chunk_tokens = full_tokens[start_index:end_index]
            
            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            
            start_index += (MAX_INPUT_LENGTH - CHUNK_OVERLAP)

        output_box.insert(tk.END, f"Document split into {len(chunks)} chunks.\n")
        output_box.update()
        
        intermediate_summaries = []
        for i, c in enumerate(chunks):
            output_box.insert(tk.END, f"  > Summarizing chunk {i+1} of {len(chunks)}...\n")
            output_box.update()
            
            summary = generate_summary(c, is_final_pass=False)
            intermediate_summaries.append(summary)
            
        current_text = "\n\n".join(intermediate_summaries)
        output_box.insert(tk.END, f"Intermediate summaries combined. Total tokens for next pass: {len(tokenizer(current_text)['input_ids'])}.\n")
        output_box.update()
        
        if pass_count > 5: 
             return "Error: Exceeded max recursive passes."


# --- GUI and Threading Functions (MODIFIED) ---

# Global references for buttons
summarize_button = None 
browse_button = None

def summarize_thread(path, output_box):
    """The main function run in a separate thread to prevent GUI freezing."""
    global summarize_button, browse_button
    try:
        # 1. GUI Start Message and Lock Buttons
        output_box.delete(1.0, tk.END)
        output_box.insert(tk.END, "STATUS: Starting summarization process...\n")
        if summarize_button and browse_button:
            summarize_button.config(state=DISABLED)
            browse_button.config(state=DISABLED)

        # 2. Read PDF Text
        pdf_text = read_pdf(path)
        if not pdf_text.strip():
            output_box.insert(tk.END, "\nError: Could not extract any readable text from the PDF. Check file format or contents.")
            return

        # 3. Recursive Summarization
        output_box.insert(tk.END, f"STATUS: Extracted {len(pdf_text)} characters of text. Beginning recursive process...\n")
        final_summary = recursive_summarize(pdf_text, output_box)
        
        # 4. Format Output to Hybrid Points
        final_summary_formatted = format_summary_to_points(final_summary)

        # 5. Final Output
        output_box.insert(tk.END, "\n\n" + "="*50 + "\n")
        output_box.insert(tk.END, " FINAL HYBRID SUMMARY \n")
        output_box.insert(tk.END, "="*50 + "\n")
        output_box.insert(tk.END, final_summary_formatted)
        output_box.insert(tk.END, "\n\nSTATUS: COMPLETE!")

    except Exception as e:
        output_box.delete(1.0, tk.END)
        output_box.insert(tk.END, f"An unexpected error occurred: {str(e)}")
        
    finally:
        # 6. Unlock Buttons
        if summarize_button and browse_button:
            summarize_button.config(state=NORMAL)
            browse_button.config(state=NORMAL)
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

def start_summarize(path, box):
    if not path or not path.lower().endswith('.pdf'):
        box.insert(tk.END, "\nPlease select a valid PDF file first.\n")
        return
    threading.Thread(target=summarize_thread, args=(path, box), daemon=True).start()

def browse(entry):
    f = filedialog.askopenfilename(filetypes=[("PDF Files", "*.pdf")])
    if f:
        entry.delete(0, tk.END)
        entry.insert(0, f)


# --- GUI Setup (MODIFIED) ---

# Initialize the modern themed root window
root = ttk.Window(themename="flatly") # Choose a modern theme like 'flatly', 'cosmo', or 'materia'
root.title("Advanced PDF Summarizer")
root.geometry("850x700") # Slightly larger window

# --- Header Frame (Title and Branding) ---
header_frame = ttk.Frame(root, padding=10)
header_frame.pack(fill=X)
ttk.Label(header_frame, text="Document Intelligence: AI Summarizer", font=("Helvetica", 16, "bold"), bootstyle="primary").pack(pady=5)
ttk.Separator(root).pack(fill=X, padx=10)


# --- Input Frame ---
input_frame = ttk.Frame(root, padding=15)
input_frame.pack(fill=X)

# Label for instruction
ttk.Label(input_frame, text="Select PDF File:", bootstyle="secondary").pack(side=LEFT, padx=(0, 10))

# Entry widget
entry = ttk.Entry(input_frame, width=60, bootstyle="info")
entry.pack(side=LEFT, fill=X, expand=True, padx=(0, 10))

# Browse Button
browse_button = ttk.Button(input_frame, text="Browse", 
                           command=lambda: browse(entry), 
                           bootstyle="secondary")
browse_button.pack(side=LEFT)


# --- Output Frame (Text Area with Scrollbar) ---
text_frame = ttk.Frame(root, padding=(15, 0))
text_frame.pack(expand=True, fill=BOTH)

# Use Scrollbar from ttk for a themed look
scrollbar = ttk.Scrollbar(text_frame, orient=VERTICAL)
scrollbar.pack(side=RIGHT, fill=Y)

# Use Text widget from tk (ttk doesn't have a Text widget)
# Set border properties to blend with the theme
output_box = tk.Text(text_frame, wrap=WORD, yscrollcommand=scrollbar.set, 
                     height=20, bg=root.cget('bg'), bd=1, relief=tk.FLAT, font=("Consolas", 10))
output_box.pack(expand=True, fill=BOTH)

scrollbar.config(command=output_box.yview)


# --- Button Frame ---
button_frame = ttk.Frame(root, padding=15)
button_frame.pack(fill=X)

# Summarize Button (Primary action button)
summarize_button = ttk.Button(button_frame, text="Summarize PDF",
          command=lambda: start_summarize(entry.get(), output_box),
          bootstyle="success-outline", width=20)
summarize_button.pack(side=LEFT, padx=(5, 50)) # Left aligned

# Exit Button
ttk.Button(button_frame, text="Exit", command=root.destroy, bootstyle="danger", width=15).pack(side=RIGHT, padx=5)

root.mainloop()