import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class RecommendationEngine:
    def __init__(self):
        self.books_df = None
        self.ratings_df = None
        self.tfidf_matrix = None
        self.cbf_sim_matrix = None
        self.cf_sim_matrix = None
        self.user_item_matrix = None
        self.vectorizer = None
        
        self.load_mock_data()
        self.train_models()

    def load_mock_data(self):
        """Mock a sample dataset of books and user ratings."""
        books_data = [
            {
                "ISBN": "1111", 
                "title": "The Hobbit", 
                "author": "J.R.R. Tolkien", 
                "description": "A quiet hobbit is whisked away into a dangerous quest to reclaim a lost kingdom from a dragon in Middle-earth.", 
                "genres": "Fantasy Adventure Classic",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1372847507i/5907.jpg"
            },
            {
                "ISBN": "2222", 
                "title": "The Lord of the Rings", 
                "author": "J.R.R. Tolkien", 
                "description": "An epic fantasy quest where a small hobbit must destroy a powerful, corrupting ring to defeat the Dark Lord Sauron.", 
                "genres": "Fantasy Adventure Classic",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1566425108i/34.jpg"
            },
            {
                "ISBN": "3333", 
                "title": "Harry Potter and the Sorcerer's Stone", 
                "author": "J.K. Rowling", 
                "description": "A young orphaned boy discovers he is a wizard, attends Hogwarts School of Witchcraft and Wizardry, and fights dark magic.", 
                "genres": "Fantasy Magic YoungAdult",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1474154022i/3.jpg"
            },
            {
                "ISBN": "4444", 
                "title": "Dune", 
                "author": "Frank Herbert", 
                "description": "A science fiction masterpiece set on a desert planet featuring politics, religion, spice, and giant sandworms.", 
                "genres": "Sci-Fi SpaceOpera Drama",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1555447414i/44767458.jpg"
            },
            {
                "ISBN": "5555", 
                "title": "Neuromancer", 
                "author": "William Gibson", 
                "description": "A matrix-hacking classic that defined the cyberpunk genre, featuring artificial intelligence, hackers, and virtual reality.", 
                "genres": "Sci-Fi Cyberpunk Action",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1554437231i/6088007.jpg"
            },
            {
                "ISBN": "6666", 
                "title": "The Great Gatsby", 
                "author": "F. Scott Fitzgerald", 
                "description": "A classic novel set in the Roaring Twenties, exploring themes of wealth, tragic love, obsession, and the American Dream.", 
                "genres": "Classic Drama Romance",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1490528560i/4671.jpg"
            },
            {
                "ISBN": "7777", 
                "title": "To Kill a Mockingbird", 
                "author": "Harper Lee", 
                "description": "A powerful drama about racial injustice, childhood innocence, and moral courage in the American Deep South.", 
                "genres": "Classic Drama Law",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1553383690i/2657.jpg"
            },
            {
                "ISBN": "8888", 
                "title": "1984", 
                "author": "George Orwell", 
                "description": "A chilling dystopian novel about a totalitarian state, heavy surveillance, thought control, and the omnipresent Big Brother.", 
                "genres": "Sci-Fi Dystopian Classic",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1532714506i/40961621.jpg"
            },
            {
                "ISBN": "9999", 
                "title": "Brave New World", 
                "author": "Aldous Huxley", 
                "description": "A dystopian look at a futuristic society controlled by genetic engineering, conditioning, consumption, and pleasure drugs.", 
                "genres": "Sci-Fi Dystopian Classic",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1547137477i/5129.jpg"
            },
            {
                "ISBN": "1010", 
                "title": "Foundation", 
                "author": "Isaac Asimov", 
                "description": "A grand space opera about the fall of a galactic empire and a specialized plan to save human knowledge using psychohistory.", 
                "genres": "Sci-Fi SpaceOpera Classic",
                "image_url": "https://images-na.ssl-images-amazon.com/images/S/compressed.photo.goodreads.com/books/1417901600i/29579.jpg"
            }
        ]
        
        ratings_data = [
            # User 1: Fantasy Lover
            {"user_id": 1, "ISBN": "1111", "rating": 5.0},
            {"user_id": 1, "ISBN": "2222", "rating": 5.0},
            {"user_id": 1, "ISBN": "3333", "rating": 4.5},
            
            # User 2: Sci-Fi Geek
            {"user_id": 2, "ISBN": "4444", "rating": 5.0},
            {"user_id": 2, "ISBN": "5555", "rating": 4.5},
            {"user_id": 2, "ISBN": "1010", "rating": 5.0},
            
            # User 3: Classics Reader
            {"user_id": 3, "ISBN": "6666", "rating": 4.5},
            {"user_id": 3, "ISBN": "7777", "rating": 5.0},
            
            # User 4: Dystopian Enthusiast
            {"user_id": 4, "ISBN": "8888", "rating": 5.0},
            {"user_id": 4, "ISBN": "9999", "rating": 4.5},
            {"user_id": 4, "ISBN": "4444", "rating": 4.0},
            
            # User 5: General / Multi-genre
            {"user_id": 5, "ISBN": "1111", "rating": 4.0},
            {"user_id": 5, "ISBN": "6666", "rating": 4.0},
            {"user_id": 5, "ISBN": "7777", "rating": 3.5},
            
            # User 6: Sci-Fi & Fantasy
            {"user_id": 6, "ISBN": "1111", "rating": 4.5},
            {"user_id": 6, "ISBN": "2222", "rating": 4.5},
            {"user_id": 6, "ISBN": "4444", "rating": 5.0},
            {"user_id": 6, "ISBN": "1010", "rating": 4.0},
            
            # User 7: Classics & Dystopian
            {"user_id": 7, "ISBN": "6666", "rating": 4.0},
            {"user_id": 7, "ISBN": "7777", "rating": 4.5},
            {"user_id": 7, "ISBN": "8888", "rating": 4.0},
            
            # User 8: Experimental / Low Ratings
            {"user_id": 8, "ISBN": "3333", "rating": 3.0},
            {"user_id": 8, "ISBN": "5555", "rating": 3.5},
            {"user_id": 8, "ISBN": "9999", "rating": 3.0},
        ]
        
        self.books_df = pd.DataFrame(books_data)
        self.ratings_df = pd.DataFrame(ratings_data)

    def train_models(self):
        """Train Content-Based Filtering and Collaborative Filtering models."""
        # 1. Content-Based Filtering (CBF) - TF-IDF Setup
        # Create metadata soup
        self.books_df['content_soup'] = self.books_df['description'] + " " + self.books_df['genres']
        
        # Fit vectorizer
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform(self.books_df['content_soup'])
        
        # Compute self-similarity
        self.cbf_sim_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        # Pivot ratings to construct user-item matrix (users as rows, items as columns)
        pivot_df = self.ratings_df.pivot(index='user_id', columns='ISBN', values='rating')
        
        # Reindex to align with books_df's exact order, filling missing with 0
        self.user_item_matrix = pivot_df.reindex(columns=self.books_df['ISBN'], fill_value=0).fillna(0)
        
        # Compute item-item cosine similarity on the transposed matrix (items as vectors of user ratings)
        self.cf_sim_matrix = cosine_similarity(self.user_item_matrix.T)

    def get_book_by_title(self, title):
        """Retrieve book details by title using case-insensitive search and fallback partial match."""
        # 1. Try exact match (case-insensitive)
        matches = self.books_df[self.books_df['title'].str.lower() == title.lower().strip()]
        if not matches.empty:
            return matches.iloc[0]
            
        # 2. Try partial match
        matches = self.books_df[self.books_df['title'].str.lower().str.contains(title.lower().strip())]
        if not matches.empty:
            return matches.iloc[0]
            
        raise KeyError(f"Book with title '{title}' not found in the catalog.")

    def get_cbf_recommendations(self, title, top_n=5):
        """Get Content-Based Filtering recommendations based on TF-IDF description similarity."""
        book = self.get_book_by_title(title)
        book_idx = self.books_df[self.books_df['ISBN'] == book['ISBN']].index[0]
        
        # Retrieve similarities and sort
        sim_scores = list(enumerate(self.cbf_sim_matrix[book_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Exclude self
        sim_scores = [x for x in sim_scores if x[0] != book_idx]
        
        recommendations = []
        for idx, score in sim_scores[:top_n]:
            rec_book = self.books_df.iloc[idx].to_dict()
            rec_book['score'] = float(score)
            recommendations.append(rec_book)
            
        return recommendations

    def get_cf_recommendations_by_book(self, title, top_n=5):
        """Get Collaborative Filtering recommendations (Item-Item CF similarity)."""
        book = self.get_book_by_title(title)
        book_idx = self.books_df[self.books_df['ISBN'] == book['ISBN']].index[0]
        
        # Retrieve similarities and sort
        sim_scores = list(enumerate(self.cf_sim_matrix[book_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Exclude self
        sim_scores = [x for x in sim_scores if x[0] != book_idx]
        
        recommendations = []
        for idx, score in sim_scores[:top_n]:
            rec_book = self.books_df.iloc[idx].to_dict()
            rec_book['score'] = float(score)
            recommendations.append(rec_book)
            
        return recommendations

    def get_hybrid_recommendations_by_book(self, title, alpha=0.5, top_n=5):
        """Get Hybrid recommendations by combining Content-Based and Collaborative Filtering scores."""
        book = self.get_book_by_title(title)
        book_idx = self.books_df[self.books_df['ISBN'] == book['ISBN']].index[0]
        
        cbf_scores = self.cbf_sim_matrix[book_idx]
        cf_scores = self.cf_sim_matrix[book_idx]
        
        # Linear combination blending
        hybrid_scores = (alpha * cbf_scores) + ((1.0 - alpha) * cf_scores)
        
        sim_scores = list(enumerate(hybrid_scores))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Exclude self
        sim_scores = [x for x in sim_scores if x[0] != book_idx]
        
        recommendations = []
        for idx, score in sim_scores[:top_n]:
            rec_book = self.books_df.iloc[idx].to_dict()
            rec_book['score'] = float(score)
            rec_book['cbf_score'] = float(cbf_scores[idx])
            rec_book['cf_score'] = float(cf_scores[idx])
            recommendations.append(rec_book)
            
        return recommendations

    def get_user_recommendations(self, user_id, alpha=0.5, top_n=5):
        """
        Recommend books for a given user ID using hybrid personalization.
        Defaults to popular books if user is not in the dataset (Cold Start).
        """
        # Handle Cold Start
        if user_id not in self.ratings_df['user_id'].unique():
            # Get popular books sorted by rating count and average rating
            popularity = self.ratings_df.groupby('ISBN').agg(
                avg_rating=('rating', 'mean'),
                rating_count=('rating', 'count')
            ).reset_index()
            
            popular_books = self.books_df.merge(popularity, on='ISBN', how='left').fillna(0)
            popular_books = popular_books.sort_values(by=['rating_count', 'avg_rating'], ascending=False)
            
            recommendations = []
            for _, row in popular_books.head(top_n).iterrows():
                rec_book = row.to_dict()
                rec_book['score'] = float(row['avg_rating']) / 5.0  # Normalize to 0-1 range
                rec_book['cbf_score'] = 0.0
                rec_book['cf_score'] = rec_book['score']
                recommendations.append(rec_book)
            return recommendations

        # 1. Collaborative Filtering: predicted rating for all items based on item-item similarity
        user_ratings = self.user_item_matrix.loc[user_id].values
        cf_pred = user_ratings.dot(self.cf_sim_matrix)
        
        # Sum of absolute similarities for normalization
        sim_sum = np.abs(self.cf_sim_matrix).sum(axis=1)
        sim_sum[sim_sum == 0] = 1e-9  # Avoid division by zero
        cf_scores = cf_pred / sim_sum

        # 2. Content-Based Filtering: dot product between user profile and items tf-idf matrix
        user_profile = user_ratings.dot(self.tfidf_matrix.toarray())
        user_profile_norm = np.linalg.norm(user_profile)
        if user_profile_norm > 0:
            user_profile = user_profile / user_profile_norm
            cbf_scores = cosine_similarity(user_profile.reshape(1, -1), self.tfidf_matrix.toarray()).flatten()
        else:
            cbf_scores = np.zeros(self.books_df.shape[0])

        # 3. Blending scores
        hybrid_scores = (alpha * cbf_scores) + ((1.0 - alpha) * cf_scores)

        # 4. Filter out items user has already rated
        user_rated_isbns = self.ratings_df[self.ratings_df['user_id'] == user_id]['ISBN'].values
        user_rated_indices = self.books_df[self.books_df['ISBN'].isin(user_rated_isbns)].index.tolist()

        sim_scores = list(enumerate(hybrid_scores))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Exclude rated books
        sim_scores = [x for x in sim_scores if x[0] not in user_rated_indices]

        recommendations = []
        for idx, score in sim_scores[:top_n]:
            rec_book = self.books_df.iloc[idx].to_dict()
            rec_book['score'] = float(score)
            rec_book['cbf_score'] = float(cbf_scores[idx])
            rec_book['cf_score'] = float(cf_scores[idx])
            recommendations.append(rec_book)
            
        return recommendations
