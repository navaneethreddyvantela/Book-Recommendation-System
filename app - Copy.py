from flask import Flask, render_template, request, jsonify
from models.recommendation_engine import RecommendationEngine

app = Flask(__name__)

# Initialize recommendation engine
engine = RecommendationEngine()

@app.route('/')
def home():
    """Render the homepage with the catalog list."""
    # Get all books to display in a catalog dropdown or autocomplete list
    catalog = engine.books_df.to_dict(orient='records')
    # Get a list of unique user IDs to show as suggestions
    user_ids = sorted([int(uid) for uid in engine.ratings_df['user_id'].unique()])
    return render_template('index.html', catalog=catalog, user_ids=user_ids)

@app.route('/recommend', methods=['POST'])
def recommend():
    """Handle recommendation request."""
    try:
        data = request.get_json() or {}
        search_type = data.get('type', 'title')  # 'title' or 'user'
        query = data.get('query', '').strip()
        alpha = float(data.get('alpha', 0.5))
        top_n = int(data.get('top_n', 5))

        # Input validation
        if not query:
            return jsonify({'success': False, 'message': 'Search query cannot be empty.'}), 400

        if search_type == 'user':
            try:
                user_id = int(query)
            except ValueError:
                return jsonify({'success': False, 'message': 'User ID must be an integer.'}), 400
            
            # Get recommendations
            recs = engine.get_user_recommendations(user_id=user_id, alpha=alpha, top_n=top_n)
            
            # Construct response details
            is_cold_start = user_id not in engine.ratings_df['user_id'].unique()
            user_ratings = []
            if not is_cold_start:
                # Find what they rated
                user_rated = engine.ratings_df[engine.ratings_df['user_id'] == user_id]
                for _, row in user_rated.iterrows():
                    book = engine.books_df[engine.books_df['ISBN'] == row['ISBN']].iloc[0]
                    user_ratings.append({
                        'title': book['title'],
                        'rating': float(row['rating'])
                    })

            return jsonify({
                'success': True,
                'search_type': 'user',
                'user_id': user_id,
                'is_cold_start': is_cold_start,
                'user_ratings': user_ratings,
                'recommendations': recs
            })

        elif search_type == 'title':
            # Find the book matching the title
            try:
                target_book = engine.get_book_by_title(query)
            except KeyError as e:
                return jsonify({'success': False, 'message': str(e)}), 404

            # Get separate and hybrid recommendation lists
            hybrid_recs = engine.get_hybrid_recommendations_by_book(title=target_book['title'], alpha=alpha, top_n=top_n)
            cbf_recs = engine.get_cbf_recommendations(title=target_book['title'], top_n=top_n)
            cf_recs = engine.get_cf_recommendations_by_book(title=target_book['title'], top_n=top_n)

            return jsonify({
                'success': True,
                'search_type': 'title',
                'target_book': target_book.to_dict(),
                'recommendations': hybrid_recs,
                'cbf_recommendations': cbf_recs,
                'cf_recommendations': cf_recs
            })

        else:
            return jsonify({'success': False, 'message': 'Invalid search type. Use "title" or "user".'}), 400

    except Exception as e:
        return jsonify({'success': False, 'message': f'An unexpected error occurred: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
