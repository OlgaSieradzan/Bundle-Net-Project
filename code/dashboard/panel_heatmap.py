# Libraries
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from data_loader import load_all_data, METRICS_FILE, DATA_PATH, XAI_PATH

# Code for visualization

def temporal_dashboard(x_raw, b_raw, behavior_names, shap_matrix, ig_matrix, neuron_names, palette, title, top_n=3, global_x_range=None, global_shap_max=None, global_ig_max=None):

        if len(x_raw.shape) == 4:
            if x_raw.shape[-1] > x_raw.shape[0]: 
                x_flat = x_raw[:, 0, 0, :].T 
            else:
                x_flat = x_raw[:, 0, 0, :]
        elif len(x_raw.shape) == 3:
            x_flat = x_raw[:, 0, :]
        else:
            x_flat = x_raw
            
        b_flat = b_raw.flatten()
        

        min_len = min(x_flat.shape[0], len(b_flat), shap_matrix.shape[0], ig_matrix.shape[0])
        x_flat = x_flat[:min_len]
        b_flat = b_flat[:min_len]
        shap_matrix = shap_matrix[:min_len]
        ig_matrix = ig_matrix[:min_len]
        
        num_neurons = x_flat.shape[1]
        
        sorted_shap = shap_matrix.T 
        sorted_ig = ig_matrix.T 
        sorted_x_raw = x_flat.T    
        sorted_names = np.array(neuron_names)

        num_classes = len(behavior_names)
        discrete_colorscale = []
        
        for i in range(num_classes):
            step_low = i / num_classes
            step_high = (i + 1) / num_classes
            c = palette[i % len(palette)]
            discrete_colorscale.append([step_low, c])
            discrete_colorscale.append([step_high, c])
            
        if isinstance(behavior_names, dict):
            b_texts = [f"Frame: {i}<br>Behavior: {behavior_names.get(int(b), str(b))}" for i, b in enumerate(b_flat)]
            ticktext = [behavior_names.get(i, str(i)) for i in range(num_classes)]
        else:
            b_texts = [f"Frame: {i}<br>Behavior: {behavior_names[int(b)]}" for i, b in enumerate(b_flat)]
            ticktext = [behavior_names[i] for i in range(num_classes)]
            
        tickvals = np.arange(num_classes) + 0.5

        fig = make_subplots(
            rows=4, cols=1, 
            shared_xaxes=True,           
            vertical_spacing=0.025,
            row_heights=[0.3, 0.1, 0.3, 0.3], 
            subplot_titles=("Raw Neuronal Activation", "Executed Behavior", "SHAP Influence", "Integrated Gradients Influence")
        )
        
        # --- PANEL 1: Raw Activation ---

        x_min = global_x_range[0] if global_x_range is not None else np.min(sorted_x_raw)
        x_max = global_x_range[1] if global_x_range is not None else np.max(sorted_x_raw)

        fig.add_trace(go.Heatmap(
            z=sorted_x_raw,
            y=sorted_names,
            colorscale='magma',
            zmin=x_min, 
            zmax=x_max, 
            colorbar=dict(title="Activation", x=1.01, y=0.88, len=0.22, yanchor="middle") 
        ), row=1, col=1)
        
        # --- PANEL 2: Behavior ---
        fig.add_trace(go.Heatmap(
            z=[b_flat],
            colorscale=discrete_colorscale,
            zmin=0,
            zmax=num_classes,
            showscale=True, 
            colorbar=dict(
                title="Behavior",
                tickvals=tickvals,
                ticktext=ticktext,
                x=1.01,
                y=0.65,
                len=0.17, 
                yanchor="middle"
            ),
            hoverinfo="text",
            text=[b_texts]
        ), row=2, col=1)
        
        # --- PANEL 3: SHAP Heatmap ---

        max_shap = global_shap_max if global_shap_max is not None else np.max(np.abs(sorted_shap))

        fig.add_trace(go.Heatmap(
            z=sorted_shap,
            y=sorted_names,
            colorscale='RdBu_r', 
            zmid=0,
            zmin=-max_shap,
            zmax=max_shap,
            colorbar=dict(title="SHAP Score", x=1.01, y=0.44, len=0.22, yanchor="middle") 
        ), row=3, col=1)
        
        # --- PANEL 4: IG Heatmap ---
        
        max_ig = global_ig_max if global_ig_max is not None else np.max(np.abs(sorted_ig))
        fig.add_trace(go.Heatmap(
            z=sorted_ig,
            y=sorted_names,
            colorscale='RdBu_r', 
            zmid=0,
            zmin=-max_ig,
            zmax=max_ig,
            colorbar=dict(title="IG Score", x=1.01, y=0.14, len=0.22, yanchor="middle") 
        ), row=4, col=1)
        
        # 5. LAYOUT & INTERACTIVITY SETTINGS
        y_default_range = [num_neurons - top_n - 0.5, num_neurons - 0.5]
        
        fig.update_layout(
            title=title,
            height=900,         
            width=1600,          
            autosize=False,
            margin=dict(l=50, r=150, b=50, t=50), 
            hovermode="x unified" 
        )

        fig.update_yaxes(range=y_default_range, title_text="Neurons", row=1, col=1)
        fig.update_yaxes(showticklabels=False, row=2, col=1, fixedrange=True) 
        fig.update_yaxes(range=y_default_range, title_text="Neurons", matches='y', row=3, col=1)
        fig.update_yaxes(range=y_default_range, title_text="Neurons", matches='y', row=4, col=1)
        
        fig.update_xaxes(title_text="Time Frames", row=4, col=1)

        fig.update_layout(template="plotly_white")
        
        return fig


def generate_temporal_diagnostics(num_worms=5, top_k=10, low_pct=10, trans_window=5):

    records = []

    for w in range(num_worms):
        x_flat, b_, shap_matrix, ig_matrix, _, neuron_array, _, _ = load_all_data(
            worm_idx=w, precomputed_data_path=DATA_PATH, xai_matrices_path=XAI_PATH
        )
        b_flat = b_.flatten()
        T, N = x_flat.shape

        change_points = np.where(b_flat[1:] != b_flat[:-1])[0] + 1
        trans_mask = np.zeros(T, dtype=bool)
        for cp in change_points:
            start = max(0, cp - trans_window)
            end = min(T, cp + trans_window + 1)
            trans_mask[start:end] = True
        steady_mask = ~trans_mask

        for metric_name, matrix in [('SHAP', shap_matrix), ('IG', ig_matrix)]:
            abs_mat = np.abs(matrix)

            global_imp = np.mean(abs_mat, axis=0)
            top_indices = np.argsort(global_imp)[::-1][:top_k]

            silence_ratios = []
            trans_ratios = []

            for n_idx in top_indices:
                x_n = x_flat[:, n_idx]
                m_n = abs_mat[:, n_idx]
                overall_mean = np.mean(m_n) + 1e-12

                thresh = np.percentile(x_n, low_pct)
                low_mask = (x_n <= thresh)
                if np.any(low_mask):
                    silence_ratios.append(np.mean(m_n[low_mask]) / overall_mean)

                if np.any(trans_mask) and np.any(steady_mask):
                    steady_mean = np.mean(m_n[steady_mask]) + 1e-12
                    trans_ratios.append(np.mean(m_n[trans_mask]) / steady_mean)

            records.append({
                'Worm': f'Worm {w + 1}',
                'Method': metric_name,
                'Silence Ratio': np.mean(silence_ratios),
                'Transition Ratio': np.mean(trans_ratios)
            })

    df = pd.DataFrame(records)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"Silence Retention (Activation ≤ P{low_pct})",
            f"Transition-to-Steady Ratio (±{trans_window} frames)"
        ),
        horizontal_spacing=0.12
    )

    colors = {'SHAP': '#8B0A50', 'IG': '#00688B'}

    for method in ['SHAP', 'IG']:
        sub = df[df['Method'] == method]

        fig.add_trace(
            go.Box(
                y=sub['Silence Ratio'],
                x=[method] * len(sub),
                name=method,
                marker_color=colors[method],
                boxpoints='all',
                jitter=0.2,
                pointpos=0,
                text=sub['Worm'],
                hovertemplate="%{text}<br>Ratio: %{y:.2f}<extra></extra>",
                showlegend=True
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Box(
                y=sub['Transition Ratio'],
                x=[method] * len(sub),
                name=method,
                marker_color=colors[method],
                boxpoints='all',
                jitter=0.2,
                pointpos=0,
                text=sub['Worm'],
                hovertemplate="%{text}<br>Ratio: %{y:.2f}<extra></extra>",
                showlegend=False
            ),
            row=1, col=2
        )


    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=2)

    fig.update_yaxes(title_text="Relative |XAI| Importance", title_font=dict(size=16), tickfont=dict(size=14), row=1, col=1)
    fig.update_yaxes(title_text="Transition / Steady |XAI| Ratio", title_font=dict(size=16), tickfont=dict(size=14), row=1, col=2)
    fig.update_xaxes(tickfont=dict(size=15))

    for ann in fig['layout']['annotations']:
        ann['font'] = dict(size=18)

    fig.update_layout(
        title=dict(
            text=f"Temporal Attribution Diagnostics (Top-{top_k} Neurons Across {num_worms} Worms)",
            font=dict(size=20)
        ),
        height=550,
        width=1100,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1, font=dict(size=16))
    )


    summary_rows = []
    for method in ['SHAP', 'IG']:
        sub = df[df['Method'] == method]
        summary_rows.append({
            'Method': method,
            f'Silence Ratio (≤P{low_pct})': f"{sub['Silence Ratio'].mean():.3f} ± {sub['Silence Ratio'].std():.3f}",
            f'Transition Ratio (±{trans_window}f)': f"{sub['Transition Ratio'].mean():.3f} ± {sub['Transition Ratio'].std():.3f}"
        })
    summary_df = pd.DataFrame(summary_rows)

    return fig, summary_df



def generate_temporal_sensitivity_boxplots(
    num_worms=5,
    top_k=10,
    silence_pcts=(5, 10, 15, 20),
    trans_windows=(2, 5, 10, 15),
    share_y_across_panels=False
):
    silence_records = []
    trans_records = []

    for w in range(num_worms):
        x_flat, b_, shap_matrix, ig_matrix, _, neuron_array, _, _ = load_all_data(
            worm_idx=w, precomputed_data_path=DATA_PATH, xai_matrices_path=XAI_PATH
        )
        b_flat = b_.flatten()
        T, _ = x_flat.shape
        change_points = np.where(b_flat[1:] != b_flat[:-1])[0] + 1

        # Prekalkulacja masek dla wszystkich okien przejść
        trans_masks = {}
        for win in trans_windows:
            mask = np.zeros(T, dtype=bool)
            for cp in change_points:
                mask[max(0, cp - win):min(T, cp + win + 1)] = True
            trans_masks[win] = mask

        for method_name, matrix in [('SHAP', shap_matrix), ('IG', ig_matrix)]:
            abs_mat = np.abs(matrix)
            top_indices = np.argsort(np.mean(abs_mat, axis=0))[::-1][:top_k]

            # 1. Silence Retention dla każdego progu percentylowego
            for pct in silence_pcts:
                ratios = []
                for n_idx in top_indices:
                    x_n = x_flat[:, n_idx]
                    m_n = abs_mat[:, n_idx]
                    overall_mean = np.mean(m_n) + 1e-12
                    low_mask = x_n <= np.percentile(x_n, pct)
                    if np.any(low_mask):
                        ratios.append(np.mean(m_n[low_mask]) / overall_mean)
                silence_records.append({
                    'Worm': f'Worm {w + 1}',
                    'Method': method_name,
                    'Setting': f'P{pct}',
                    'Value': np.mean(ratios)
                })

            # 2. Transition-to-Steady dla każdej szerokości okna
            for win in trans_windows:
                t_mask = trans_masks[win]
                s_mask = ~t_mask
                ratios = []
                for n_idx in top_indices:
                    m_n = abs_mat[:, n_idx]
                    if np.any(t_mask) and np.any(s_mask):
                        steady_mean = np.mean(m_n[s_mask]) + 1e-12
                        ratios.append(np.mean(m_n[t_mask]) / steady_mean)
                trans_records.append({
                    'Worm': f'Worm {w + 1}',
                    'Method': method_name,
                    'Setting': f'±{win}f',
                    'Value': np.mean(ratios)
                })

    df_sil = pd.DataFrame(silence_records)
    df_tr = pd.DataFrame(trans_records)

    fig = make_subplots(
        rows=1, cols=2,
        shared_yaxes=share_y_across_panels,
        subplot_titles=(
            "Silence Retention Ratio (R_silence)",
            "Transition-to-Steady Ratio (R_trans)"
        ),
        horizontal_spacing=0.08
    )

    colors = {'SHAP': '#8B0A50', 'IG': '#00688B'}

    for method in ['SHAP', 'IG']:
        sub_sil = df_sil[df_sil['Method'] == method]
        sub_tr = df_tr[df_tr['Method'] == method]

        fig.add_trace(
            go.Box(
                x=sub_sil['Setting'],
                y=sub_sil['Value'],
                name=method,
                legendgroup=method,
                marker_color=colors[method],
                boxpoints='all',
                jitter=0.25,
                pointpos=0,
                text=sub_sil['Worm'],
                hovertemplate="%{text} (%{x})<br>Ratio: %{y:.3f}<extra></extra>",
                showlegend=True
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Box(
                x=sub_tr['Setting'],
                y=sub_tr['Value'],
                name=method,
                legendgroup=method,
                marker_color=colors[method],
                boxpoints='all',
                jitter=0.25,
                pointpos=0,
                text=sub_tr['Worm'],
                hovertemplate="%{text} (%{x})<br>Ratio: %{y:.3f}<extra></extra>",
                showlegend=False
            ),
            row=1, col=2
        )

    # Linia bazowa y = 1.0
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=2)

    fig.update_xaxes(title_text="Activation Percentile Threshold", title_font=dict(size=15), tickfont=dict(size=14), row=1, col=1)
    fig.update_xaxes(title_text="Transition Window Width", title_font=dict(size=15), tickfont=dict(size=14), row=1, col=2)
    fig.update_yaxes(title_text="Ratio Value", title_font=dict(size=15), tickfont=dict(size=14), row=1, col=1)

    for ann in fig['layout']['annotations']:
        ann['font'] = dict(size=17)

    fig.update_layout(
        boxmode='group',
        boxgroupgap=0.25,
        boxgap=0.15,
        height=520,
        width=1200,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1, font=dict(size=15)),
        margin=dict(t=90, b=60, l=65, r=30)
    )

    return fig



def generate_temporal_emd_analysis(num_worms=5, top_pcts=(5, 10)):
    
    records = []

    for w in range(num_worms):
        x_flat, _, shap_matrix, ig_matrix, _, _, _, _ = load_all_data(
            worm_idx=w, precomputed_data_path=DATA_PATH, xai_matrices_path=XAI_PATH
        )
        T = x_flat.shape[0]
        t_grid = np.linspace(0.0, 1.0, T)
        u_weights = np.full(T, 1.0 / T)

        sources = {
            'Raw Activation': np.abs(x_flat),
            'SHAP': np.abs(shap_matrix),
            'IG': np.abs(ig_matrix)
        }

        for top_pct in top_pcts:
            q = 100 - top_pct  # np. Top 5% -> 95. percentyl
            for name, mat in sources.items():
                thresh = np.percentile(mat, q)
                density = np.sum(mat >= thresh, axis=1).astype(float)

                if np.sum(density) == 0:
                    emd_val = 0.0
                else:
                    p_weights = density / np.sum(density)
                    emd_val = wasserstein_distance(t_grid, t_grid, u_weights=p_weights, v_weights=u_weights)

                records.append({
                    'Worm': f'Worm {w + 1}',
                    'Source': name,
                    'Threshold': f'Top {top_pct}%',
                    'EMD': emd_val
                })

    df = pd.DataFrame(records)

    # Wykres grupowanych boxplotów
    fig = go.Figure()
    colors = {'Raw Activation': '#555555', 'SHAP': '#8B0A50', 'IG': '#00688B'}

    for name in ['Raw Activation', 'SHAP', 'IG']:
        sub = df[df['Source'] == name]
        fig.add_trace(go.Box(
            x=sub['Threshold'],
            y=sub['EMD'],
            name=name,
            marker_color=colors[name],
            boxpoints='all',
            jitter=0.25,
            pointpos=0,
            text=sub['Worm'],
            hovertemplate="%{text} (%{x})<br>EMD: %{y:.4f}<extra></extra>"
        ))

    fig.update_layout(
        title=dict(text="Temporal Concentration (EMD vs. Uniform Distribution)", font=dict(size=18)),
        xaxis_title="Salient Attribution Threshold",
        yaxis_title="Earth Mover's Distance (EMD)",
        boxmode='group',
        template="plotly_white",
        height=500,
        width=850,
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1, font=dict(size=14))
    )

    # Tabela podsumowująca Mean ± SD
    summary = (
        df.groupby(['Threshold', 'Source'])['EMD']
        .agg(lambda s: f"{s.mean():.4f} ± {s.std():.4f}")
        .unstack('Source')
        .reset_index()
    )

    return fig, summary