import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import LayerIntegratedGradients
from datasets import load_dataset
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import random
from typing import List, Tuple
import re

# page config
st.set_page_config(
    page_title="DistilBERT Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
    }
    .positive {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #c3e6cb;
    }
    .negative {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #f5c6cb;
    }
    .stTextArea textarea {
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_tokenizer():
    """Load the fine-tuned model and tokenizer"""
    try:
        tokenizer = AutoTokenizer.from_pretrained("emandana/distil_bert_imdb_reviews")
        model = AutoModelForSequenceClassification.from_pretrained("emandana/distil_bert_imdb_reviewss")

        model.eval()
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

@st.cache_data
def load_test_dataset():
    try:
        with st.spinner("Loading IMDB test dataset..."):
            ds_test = load_dataset("stanfordnlp/imdb", split="test")
        return ds_test
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

def explain_with_layer_ig(text: str, model, tokenizer, target_class=None) -> Tuple[str, float, List[Tuple[str, float]]]:
    """Generate explanations using LayerIntegratedGradients"""
    
    # encode text
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    
    # get prediction
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence = torch.max(probabilities).item() 
        pred_id = torch.argmax(outputs.logits, dim=-1).item()
        pred_label = "Positive" if pred_id == 1 else "Negative"
    
    if target_class is None:
        target_class = pred_id
    
    # forward function
    def forward_func(input_ids, attention_mask):
        return model(input_ids=input_ids, attention_mask=attention_mask).logits
    
    # how layer IG works
    # step 1: reating a baseline, a "neutral" input (all padding tokens)
    # step 2: interpolating, creating a path from baseline to the actual input
    # step 3: computing gradients at each step along this path, measuring how the prediction changes
    # step 4: integrating by umming up these gradients to get final attribution scores

    # layer IG on embedding layer
    lig = LayerIntegratedGradients(forward_func, model.get_input_embeddings())
    
    # create baseline (all PAD tokens)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    baseline_ids = torch.full_like(input_ids, pad_token_id)
    
    # compute attributions 
    attributions = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        target=target_class, # explain the specific class prediction
        additional_forward_args=(attention_mask,),
        n_steps=50 # using 50 interpolation steps
    )
    
    # sum across embedding dimension and normalize 
    attributions = attributions.sum(dim=-1).squeeze(0)
    norm = torch.norm(attributions)
    if norm > 0:
        attributions = attributions / norm
    
    # get tokens
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    
    # pair tokens with attributions
    token_attributions = list(zip(tokens, attributions.detach().cpu().numpy()))
    
    return pred_label, confidence, token_attributions

def create_interactive_visualization(text: str, token_attributions: List[Tuple[str, float]], prediction: str):
    """Create interactive visualization using Plotly"""
    
    # filter out special tokens and reconstruct text
    filtered_attributions = [(token, score) for token, score in token_attributions 
                           if token not in ['[CLS]', '[SEP]', '[PAD]']]
    
    if not filtered_attributions:
        return None
    
    # prepare data for visualization
    tokens = []
    scores = []
    colors = []
    hover_texts = []
    
    max_abs_score = max([abs(s) for _, s in filtered_attributions]) if filtered_attributions else 1
    
    for token, score in filtered_attributions:
        display_token = token.replace('##', '')
        tokens.append(display_token)
        scores.append(score)
        
        # normalize score for color intensity
        intensity = min(abs(score) / max_abs_score, 1.0) if max_abs_score > 0 else 0
        
        # determine color based on contribution
        if (prediction == "Positive" and score > 0) or (prediction == "Negative" and score < 0):
            # supports prediction - green
            colors.append(f'rgba(0, 150, 0, {intensity * 0.8})')
            influence = "Supports"
        else:
            # opposes prediction - red  
            colors.append(f'rgba(200, 0, 0, {intensity * 0.8})')
            influence = "Opposes"
        
        hover_texts.append(f"Token: {display_token}<br>Score: {score:.4f}<br>{influence} {prediction.lower()} sentiment")
    fig = go.Figure()
    
    # add invisible scatter plot for hover functionality
    fig.add_trace(go.Scatter(
        x=list(range(len(tokens))),
        y=[1] * len(tokens),
        mode='markers+text',
        text=tokens,
        textposition='middle center',
        textfont=dict(size=14, color='black'),
        hovertemplate='%{customdata}<extra></extra>',
        customdata=hover_texts,
        marker=dict(
            size=20,
            color=colors,
            line=dict(width=1, color='black'),
            opacity=0.8
        ),
        showlegend=False
    ))
    
    fig.update_layout(
        title="Token Attribution Visualization",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=200,
        margin=dict(l=20, r=20, t=40, b=20),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def create_word_cloud_style_viz(token_attributions: List[Tuple[str, float]], prediction: str):
    """Create a word-cloud style visualization with colored text"""
    
    # filter out special tokens
    filtered_attributions = [(token, score) for token, score in token_attributions 
                           if token not in ['[CLS]', '[SEP]', '[PAD]']]
    
    if not filtered_attributions:
        return ""
    
    max_abs_score = max([abs(s) for _, s in filtered_attributions]) if filtered_attributions else 1
    
    # create HTML for colored text blocks
    html_parts = []
    html_parts.append('<div style="line-height: 2.5; font-size: 16px; padding: 15px; border: 1px solid #ddd; border-radius: 8px; background-color: #f9f9f9;">')
    
    for token, score in filtered_attributions:
        display_token = token.replace('##', '').strip()
        if not display_token:
            continue
            
        # color intensity
        intensity = min(abs(score) / max_abs_score, 1.0) if max_abs_score > 0 else 0
        
        # background color
        if (prediction == "Positive" and score > 0) or (prediction == "Negative" and score < 0):
            # supports prediction - green
            bg_color = f'rgba(144, 238, 144, {intensity * 0.8})'
            border_color = 'green'
        else:
            # opposes prediction - red
            bg_color = f'rgba(255, 182, 193, {intensity * 0.8})'  
            border_color = 'red'
        
        # token span
        html_parts.append(
            f'<span style="background-color: {bg_color}; '
            f'padding: 4px 6px; margin: 2px; border-radius: 4px; '
            f'border: 1px solid {border_color}; display: inline-block; '
            f'font-weight: {"bold" if intensity > 0.5 else "normal"};" '
            f'title="Score: {score:.4f}">{display_token}</span>'
        )
    
    html_parts.append('</div>')
    html_parts.append('<p style="font-size: 12px; color: #666; margin-top: 10px;">')
    html_parts.append('💡 <span style="background-color: rgba(144, 238, 144, 0.8); padding: 2px;">Green</span> supports the prediction, ')
    html_parts.append('<span style="background-color: rgba(255, 182, 193, 0.8); padding: 2px;">Red</span> opposes it. Hover for exact scores.</p>')
    
    return ''.join(html_parts)

def create_attribution_chart(token_attributions: List[Tuple[str, float]], prediction: str):
    """Create a bar chart of token attributions"""
    
    # filter and prepare data
    filtered_data = [(token.replace('##', ''), score) for token, score in token_attributions 
                    if token not in ['[CLS]', '[SEP]', '[PAD]']]
    
    if not filtered_data:
        return None
    
    # sort by absolute attribution value
    sorted_data = sorted(filtered_data, key=lambda x: abs(x[1]), reverse=True)[:15]  # Top 15
    tokens, scores = zip(*sorted_data)
    
    colors = ['green' if score > 0 else 'red' for score in scores]
    
    fig = go.Figure(data=[
        go.Bar(
            x=list(tokens),
            y=list(scores),
            marker_color=colors,
            text=[f'{score:.3f}' for score in scores],
            textposition='auto',
            hovertemplate='<b>%{x}</b><br>Attribution: %{y:.4f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=f'Top Token Attributions - {prediction} Prediction',
        xaxis_title='Tokens',
        yaxis_title='Attribution Score',
        template='plotly_white',
        height=400
    )
    
    fig.update_xaxes(tickangle=45)
    
    return fig

def main():
    st.markdown('<h1 class="main-header">🎬 DistilBERT Movie Review Sentiment Analysis</h1>', unsafe_allow_html=True)
    
    # load model and dataset
    tokenizer, model = load_model_and_tokenizer()
    ds_test = load_test_dataset()
    
    # sidebar
    st.sidebar.header("⚙️ Options")
    
    # input method selection
    input_method = st.sidebar.radio(
        "Choose input method:",
        ["Write your own review", "Load from test dataset"]
    )
    
    # main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Movie Review Input")
        
        if input_method == "Write your own review":
            review_text = st.text_area(
                "Enter your movie review:",
                placeholder="Write your movie review here... e.g., 'This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout.'",
                height=150
            )
        else:
            if ds_test is not None:
                # random sample selection
                if st.button("🎲 Load Random Sample"):
                    st.session_state.sample_idx = random.randint(0, len(ds_test) - 1)
                
                if 'sample_idx' not in st.session_state:
                    st.session_state.sample_idx = 0
                
                sample_idx = st.sidebar.slider(
                    "Select sample index:",
                    0, len(ds_test) - 1,
                    st.session_state.sample_idx
                )
                
                sample = ds_test[sample_idx]
                review_text = sample['text']
                actual_label = "Positive" if sample['label'] == 1 else "Negative"
                
                st.text_area("Selected review:", value=review_text, height=102, disabled=True)
                st.info(f"**Actual Label:** {actual_label}")
            else:
                review_text = ""
                st.error("Could not load test dataset")
    
    with col2:
        st.header("🎯 Model Info")
        st.info("""
        **Model:** DistilBERT fine-tuned on IMDB
        
        **Task:** Binary sentiment classification
        
        **Classes:** 
        - Positive (1)
        - Negative (0)
        
        **Interpretation:** LayerIntegratedGradients
        """)
    
    # analysis section
    if review_text.strip():
        st.header("🔍 Analysis Results")
        
        with st.spinner("Analyzing sentiment and generating explanations..."):
            try:
                prediction, confidence, token_attributions = explain_with_layer_ig(
                    review_text, model, tokenizer
                )
                
                # display prediction
                prediction_class = "positive" if prediction == "Positive" else "negative"
                st.markdown(f'''
                <div class="prediction-box {prediction_class}">
                    Predicted Sentiment: {prediction} (Confidence: {confidence:.2%})
                </div>
                ''', unsafe_allow_html=True)
                
                # text Attribution Visualization with hover
                st.subheader("🎨 Text Attribution Visualization")
                html_viz = create_word_cloud_style_viz(token_attributions, prediction)
                if html_viz:
                    #st.components.v1.html(html_viz, height=200)
                    scrollable_html = f"""
                    <div style="max-height:200px; overflow-y:auto;">
                        {html_viz}
                    </div>
                    """
                    st.components.v1.html(scrollable_html, height=350, scrolling=True)

                
                # attribution chart
                st.subheader("📊 Attribution Analysis")
                fig = create_attribution_chart(token_attributions, prediction)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                
                # summary statistics
                col1, col2, col3 = st.columns(3)
                
                filtered_attrs = [score for token, score in token_attributions 
                                if token not in ['[CLS]', '[SEP]', '[PAD]']]
                
                with col1:
                    st.metric("Avg. Attribution", f"{np.mean(filtered_attrs):.4f}")
                
                with col2:
                    st.metric("Max Attribution", f"{np.max(filtered_attrs):.4f}")
                
                with col3:
                    st.metric("Min Attribution", f"{np.min(filtered_attrs):.4f}")
                
                # top contributing tokens
                with st.expander("🏆 Top Contributing Tokens"):
                    filtered_data = [(token.replace('##', ''), score) for token, score in token_attributions 
                                   if token not in ['[CLS]', '[SEP]', '[PAD]']]
                    sorted_attrs = sorted(filtered_data, key=lambda x: abs(x[1]), reverse=True)[:10]
                    
                    for i, (token, score) in enumerate(sorted_attrs, 1):
                        influence = "supports" if (prediction == "Positive" and score > 0) or (prediction == "Negative" and score < 0) else "opposes"
                        st.write(f"{i}. **'{token}'**: {score:.4f} ({influence} {prediction.lower()} sentiment)")
                
            except Exception as e:
                st.error(f"Error during analysis: {e}")
    
    else:
        st.info("👆 Please enter a movie review or load a sample to start the analysis!")
    
    # footer
    st.markdown("---")
    st.markdown("Built using Streamlit, DistilBERT, and Captum")

if __name__ == "__main__":
    main()