# simulator.py - Analytical engines (Scikit-Learn, Pandas, NumPy, GPT-4 API)
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from openai import OpenAI

class AnalyticsEngine:
    @staticmethod
    def run_customer_segmentation(db):
        """Load customers from database and run Scikit-Learn KMeans clustering."""
        cursor = db.get_connection().cursor()
        cursor.execute("SELECT id, name, spend_score, loyalty_score, purchase_freq, age, gender, preferred_channel, clv_value FROM customers")
        rows = cursor.fetchall()
        
        columns = ['id', 'name', 'spend_score', 'loyalty_score', 'purchase_freq', 'age', 'gender', 'preferred_channel', 'clv_value']
        df = pd.DataFrame(rows, columns=columns)
        
        if len(df) < 5:
            # Not enough rows to cluster, return raw dataframe
            df['cluster'] = 0
            df['persona'] = 'General'
            return df
            
        # Select features for KMeans clustering
        X = df[['spend_score', 'loyalty_score']].values
        
        # Fit KMeans clustering
        kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
        df['cluster'] = kmeans.fit_predict(X)
        
        # Map clusters to logical marketing personas based on centroids
        centers = kmeans.cluster_centers_
        
        # Sort clusters by spend (X) and loyalty (Y) to assign names
        # Cluster 0-3 mapping based on centers
        cluster_mapping = {}
        for c_id, center in enumerate(centers):
            cx, cy = center
            if cx > 65 and cy > 65:
                cluster_mapping[c_id] = 'Loyal Champions'
            elif cx > 55 and cy <= 65:
                cluster_mapping[c_id] = 'Tech Enthusiasts'
            elif cx <= 55 and cy <= 50:
                cluster_mapping[c_id] = 'Price-Sensitive Bargain Hunters'
            else:
                cluster_mapping[c_id] = 'New Explorers'
                
        df['persona'] = df['cluster'].map(cluster_mapping)
        return df

    @staticmethod
    def run_campaign_prediction(budget, persona, tone, weights):
        """Simulate campaign metrics based on channel allocations and segment rules."""
        # Normalize weights
        tot = sum(weights.values())
        norm_weights = {k: (v / tot if tot > 0 else 0) for k, v in weights.items()}

        # Base parameters: CPC, CTR (%), ConvRate (%)
        channels = {
            'Email': {'cpc': 0.15, 'ctr': 12.0, 'conv': 3.5},
            'Social Media': {'cpc': 0.85, 'ctr': 3.2, 'conv': 2.2},
            'Search Engine': {'cpc': 1.40, 'ctr': 4.5, 'conv': 3.8},
            'SMS': {'cpc': 0.25, 'ctr': 8.5, 'conv': 4.5}
        }

        # Segment affinity multipliers
        seg_mod, email_m, social_m, search_m, sms_m = 1.0, 1.0, 1.0, 1.0, 1.0

        if persona == 'Loyal Champions':
            email_m, sms_m, social_m, seg_mod = 2.2, 1.4, 0.8, 1.5
        elif persona == 'Tech Enthusiasts':
            social_m, search_m, email_m, seg_mod = 1.8, 1.4, 0.7, 1.2
        elif persona == 'Price-Sensitive Bargain Hunters':
            sms_m, email_m, social_m, seg_mod = 2.0, 1.3, 1.1, 0.9
        elif persona == 'New Explorers':
            search_m, social_m, email_m, seg_mod = 1.8, 1.3, 0.6, 0.8

        # Tone modifiers
        tone_m = 1.0
        if persona == 'Tech Enthusiasts' and tone == 'Educational':
            tone_m = 1.3
        elif persona == 'Price-Sensitive Bargain Hunters' and tone == 'Urgency-based':
            tone_m = 1.45
        elif persona == 'Loyal Champions' and tone == 'Professional':
            tone_m = 1.2
        elif persona == 'Loyal Champions' and tone == 'Humorous':
            tone_m = 1.1

        total_clicks = 0
        total_convs = 0

        for ch, w in norm_weights.items():
            if w <= 0:
                continue
            ch_budget = budget * w
            base = channels[ch]
            
            cpc = base['cpc']
            ctr = base['ctr']
            conv = base['conv']

            # Apply segment modifiers
            if ch == 'Email':
                ctr *= email_m
                conv *= email_m
            elif ch == 'Social Media':
                ctr *= social_m
                conv *= social_m
            elif ch == 'Search Engine':
                ctr *= search_m
                conv *= search_m
            elif ch == 'SMS':
                ctr *= sms_m
                conv *= sms_m

            # Apply global tone and general segment scale
            conv *= tone_m * seg_mod

            clicks = ch_budget / cpc
            convs = clicks * (conv / 100.0)

            total_clicks += clicks
            total_convs += convs

        # Summarize output
        avg_ctr = (total_clicks / (budget * 50)) * 100
        ctr_val = float(np.clip(avg_ctr, 1.2, 22.4))
        conv_rate_val = float(np.clip((total_convs / total_clicks * 100) if total_clicks > 0 else 0, 0.5, 15.0))
        
        clicks_val = int(round(total_clicks))
        conversions_val = int(round(total_convs))
        
        reach_val = int(round(budget * (4.2 + np.random.uniform(0, 1.5)) * (norm_weights['Social Media'] * 2.5 + norm_weights['Search Engine'] * 1.5 + norm_weights['Email'] * 0.8 + norm_weights['SMS'] * 1.2)))

        avg_ticket = 85
        if persona == 'Loyal Champions': avg_ticket = 160
        elif persona == 'Tech Enthusiasts': avg_ticket = 220
        elif persona == 'Price-Sensitive Bargain Hunters': avg_ticket = 45
        elif persona == 'New Explorers': avg_ticket = 65

        revenue_val = int(round(conversions_val * avg_ticket))
        roi_val = float(round(revenue_val / budget, 2)) if budget > 0 else 0.0
        cpa_val = float(round(budget / conversions_val, 2)) if conversions_val > 0 else 0.0

        return {
            'reach': reach_val,
            'clicks': clicks_val,
            'conversions': conversions_val,
            'ctr': round(ctr_val, 2),
            'conv_rate': round(conv_rate_val, 2),
            'cpa': cpa_val,
            'revenue': revenue_val,
            'roi': roi_val
        }

    @staticmethod
    def analyze_sentiment_local(text):
        """Run standard rule-based NLP sentiment check on reviews."""
        clean = text.lower().replace('.', '').replace(',', '')
        words = clean.split()
        
        pos_words = ['love', 'great', 'excellent', 'amazing', 'perfect', 'awesome', 'best', 'fast', 'quick', 'easy', 'helpful']
        neg_words = ['hate', 'bad', 'terrible', 'slow', 'worst', 'broken', 'disappointed', 'fail', 'error', 'expensive', 'annoying']
        
        score = 0.0
        matches = 0
        
        for w in words:
            if w in pos_words:
                score += 0.25
                matches += 1
            if w in neg_words:
                score -= 0.25
                matches += 1
                
        if matches > 0:
            score = np.clip(score / np.sqrt(matches), -1.0, 1.0)
            
        sentiment = 'neutral'
        if score > 0.15:
            sentiment = 'positive'
        elif score < -0.15:
            sentiment = 'negative'
            
        topics = []
        topic_map = {
            'Checkout': ['checkout', 'buy', 'pay', 'order', 'cart'],
            'Pricing': ['price', 'pricing', 'cost', 'expensive', 'money'],
            'Coupon': ['coupon', 'code', 'discount', 'promo', 'offer'],
            'Support': ['support', 'help', 'service', 'chat', 'agent'],
            'Shipping': ['shipping', 'delivery', 'package', 'post'],
            'App Crash': ['crash', 'bug', 'error', 'freeze', 'app']
        }
        
        for topic, keywords in topic_map.items():
            if any(k in clean for k in keywords):
                topics.append(topic)
                
        if not topics:
            topics.append('General Feedback')
            
        return {
            'sentiment': sentiment,
            'score': round(float(score), 2),
            'topics': ",".join(topics)
        }


class GPT4Copilot:
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.client = None
        if api_key:
            self.client = OpenAI(api_key=api_key)

    def generate_marketing_copy(self, brief, channel, segment):
        """Generate tailored ad copy using GPT-4 if key is provided, else use template simulation."""
        if self.client:
            try:
                system_prompt = "You are an expert AI growth copywriter. Write highly conversion-focused, persona-tailored marketing content."
                user_prompt = f"""
                Write ad/campaign content for:
                - Target Segment: {segment}
                - Channel: {channel}
                - Product Brief: {brief}

                Output must be in JSON format with exactly three fields:
                1. "headline" (string)
                2. "body" (string)
                3. "cta" (string)
                4. "reasoning" (brief sentence explaining copy psychology based on the target segment)
                """
                response = self.client.chat.completions.create(
                    model="gpt-4o",  # Modern standard GPT-4 model
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"}
                )
                import json
                result = json.loads(response.choices[0].message.content)
                return result
            except Exception as e:
                # Fallback to templates on API failures
                return self._simulate_copy(brief, channel, segment, error=str(e))
        else:
            return self._simulate_copy(brief, channel, segment)

    def generate_campaign_insights(self, campaigns_df):
        """Ask GPT-4 to review current campaigns and provide optimization guidelines."""
        data_summary = campaigns_df.to_string(index=False)
        
        if self.client:
            try:
                system_prompt = "You are an expert Chief Marketing Officer (CMO) AI assistant."
                user_prompt = f"""
                Review these active marketing campaign stats and provide 3 concrete optimization recommendations.
                
                Active Campaigns Data:
                {data_summary}

                Output must be in JSON format containing an array "recommendations" of objects. Each object needs:
                - "title": (Summary of recommendation)
                - "message": (Detailed action plan)
                - "impact": (Expected percentage lift or saving)
                """
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"}
                )
                import json
                result = json.loads(response.choices[0].message.content)
                return result.get("recommendations", [])
            except Exception as e:
                return self._simulate_insights(error=str(e))
        else:
            return self._simulate_insights()

    def _simulate_copy(self, brief, channel, segment, error=None):
        """Fallback simulation for generative copywriting when API key is offline."""
        headline = "⚡ VIP Exclusive Launch Alert"
        body = f"Hey customer,\n\nWe know you love high-performance gear. Check out our newest release: {brief}. Engineered for your lifestyle."
        cta = "Unlock 20% Member discount"
        reasoning = "Template fallback. Connect GPT-4 API to see custom generated copy."
        
        if error:
            reasoning = f"GPT-4 API Error: {error}. Switched to local heuristic templates."

        if segment == 'Tech Enthusiasts':
            headline = f"⚙️ Spec Spotlight: The New {brief}"
            body = f"Hi Tech enthusiast,\n\nExperience sound like never before. Our new release: {brief} features ultra-low latency, Bluetooth 5.4, and hybrid noise cancellation."
            cta = "Review Technical Specifications"
        elif segment == 'Price-Sensitive Bargain Hunters':
            headline = f"🔥 Slash 40% Off: New {brief}!"
            body = f"Hey deal hunter,\n\nWhy pay retail prices? Use code SAVINGS at checkout to secure your {brief} for 40% off. Deal ends in 24 hours."
            cta = "Shop Flash Sale"

        return {
            "headline": headline,
            "body": body,
            "cta": cta,
            "reasoning": reasoning
        }

    def _simulate_insights(self, error=None):
        """Fallback simulation for marketing recommendations."""
        msg = "" if not error else f" (API Error: {error})"
        return [
            {
                "title": "Email Budget Optimization" + msg,
                "message": "Email is outperforming other channels with 6.8x ROI. Shift 15% budget from Facebook ads into automated cart recovery email campaigns.",
                "impact": "ROI +12% Lift"
            },
            {
                "title": "Persona Targeting Refinement",
                "message": "Tech Enthusiast segment is responding strongly to Social Media. Focus search ad budget on tech keyword listings to lower CPA.",
                "impact": "CPA -18% reduction"
            }
        ]
