from models.recommendation_engine import RecommendationEngine

def main():
    print("Initializing Recommendation Engine...")
    engine = RecommendationEngine()
    
    print("\n--- Testing Content-Based & Hybrid Recommendations for 'The Hobbit' ---")
    title = "The Hobbit"
    recs = engine.get_hybrid_recommendations_by_book(title, alpha=0.5, top_n=3)
    for i, r in enumerate(recs):
        print(f"{i+1}. {r['title']} by {r['author']} (Score: {r['score']:.4f}, Content: {r['cbf_score']:.4f}, CF: {r['cf_score']:.4f})")

    print("\n--- Testing User Recommendations for User 1 (Likes Fantasy) ---")
    recs_u1 = engine.get_user_recommendations(user_id=1, alpha=0.5, top_n=3)
    for i, r in enumerate(recs_u1):
        print(f"{i+1}. {r['title']} by {r['author']} (Score: {r['score']:.4f}, Content: {r['cbf_score']:.4f}, CF: {r['cf_score']:.4f})")

    print("\n--- Testing Cold Start Recommendations for User 99 (New User) ---")
    recs_u99 = engine.get_user_recommendations(user_id=99, alpha=0.5, top_n=3)
    for i, r in enumerate(recs_u99):
        print(f"{i+1}. {r['title']} by {r['author']} (Score: {r['score']:.4f})")

    print("\nTests completed successfully!")

if __name__ == '__main__':
    main()
