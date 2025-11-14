import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from collections import Counter
import regex as re
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class ImprovedPhonemeTokenizer:
    """Улучшенный токенизатор с правильной обработкой японских фонем"""
    
    def __init__(self):
        self.special_tokens = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3}
        self.vocab = None
        self.reverse_vocab = None
        
    def build_vocab(self, ipa_texts):
        """Построение словаря только на основе IPA"""
        counter = Counter()
        
        for text in ipa_texts:
            # Токенизируем IPA с учетом японской фонологии
            tokens = self._tokenize_ipa(text)
            counter.update(tokens)
        
        self.vocab = {**self.special_tokens}
        for token, count in counter.most_common():
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
        
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Словарь построен: {len(self.vocab)} токенов")
        return self.vocab
    
    def _tokenize_ipa(self, text):
        """Токенизация IPA с учетом японской фонетики"""
        # Улучшенное разбиение на фонемы
        pattern = r'([a-zA-Z][ːʲ̃]?|ŋ|ɴ|ː|ʲ|̃|[ˌˈ])'
        tokens = re.findall(pattern, text)
        return [token for token in tokens if token.strip() and token != ' ']
    
    def encode(self, text, max_length=128):
        """Кодирование IPA текста"""
        tokens = self._tokenize_ipa(text)
        indices = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens]
        
        # Добавляем специальные токены
        indices = [self.vocab['<bos>']] + indices + [self.vocab['<eos>']]
        
        # Паддинг
        if len(indices) < max_length:
            indices += [self.vocab['<pad>']] * (max_length - len(indices))
        else:
            indices = indices[:max_length-1] + [self.vocab['<eos>']]
            
        return indices
    
    def decode(self, indices):
        """Декодирование индексов в текст"""
        tokens = []
        for idx in indices:
            if idx in self.reverse_vocab:
                token = self.reverse_vocab[idx]
                if token not in ['<pad>', '<bos>', '<eos>']:
                    tokens.append(token)
        return ''.join(tokens)

class CNNLSTMSegmenter(nn.Module):
    """Гибридная CNN-LSTM модель для сегментации"""
    
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # CNN для локальных паттернов
        self.conv1d = nn.Conv1d(embedding_dim, 64, kernel_size=3, padding=1)
        self.batch_norm = nn.BatchNorm1d(64)
        
        # Bidirectional LSTM для контекста
        self.lstm = nn.LSTM(
            64, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout
        )
        
        # Внимание
        self.attention = nn.MultiheadAttention(
            hidden_dim * 2, num_heads=4, dropout=dropout, batch_first=True
        )
        
        # Классификатор
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, attention_mask=None):
        # Embedding
        x_emb = self.embedding(x)  # [batch, seq_len, emb_dim]
        
        # CNN
        x_conv = x_emb.transpose(1, 2)  # [batch, emb_dim, seq_len]
        x_conv = self.conv1d(x_conv)
        x_conv = self.batch_norm(x_conv)
        x_conv = F.relu(x_conv)
        x_conv = x_conv.transpose(1, 2)  # [batch, seq_len, features]
        
        # LSTM
        lstm_out, _ = self.lstm(x_conv)
        
        # Attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Residual connection
        combined = lstm_out + attn_out
        
        # Classification
        logits = self.classifier(combined)
        
        return logits

class MLPhonemeSegmenter:
    """ML-сегментатор для тестирования сохраненной модели"""
    
    def __init__(self, model_path=None):
        self.tokenizer = ImprovedPhonemeTokenizer()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self.model = None
        self.current_threshold = 0.3
        
        if model_path:
            self.load_model(model_path)
    
    def initialize_model(self, vocab_size):
        """Инициализация модели"""
        self.model = CNNLSTMSegmenter(vocab_size)
        self.model.to(self.device)
    
    def load_model(self, path):
        """Загрузка модели"""
        print(f"Загрузка модели из {path}...")
        checkpoint = torch.load(path, map_location=self.device)
        
        self.tokenizer.vocab = checkpoint['tokenizer_vocab']
        self.tokenizer.reverse_vocab = checkpoint['tokenizer_reverse_vocab']
        
        vocab_size = len(self.tokenizer.vocab)
        self.initialize_model(vocab_size)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        print(f"Модель успешно загружена из {path}")
    
    def predict_boundaries(self, ipa_text, threshold=0.3):
        """Предсказание границ"""
        if self.model is None:
            return self._rule_based_segment(ipa_text)
            
        self.model.eval()
        
        encoded = self.tokenizer.encode(ipa_text)
        phonemes_tensor = torch.tensor([encoded]).to(self.device)
        
        with torch.no_grad():
            logits = self.model(phonemes_tensor)
            probabilities = torch.softmax(logits, dim=-1)
            boundary_probs = probabilities[0, :, 1].cpu().numpy()
            
            # Применяем порог
            predictions = (boundary_probs > threshold).astype(int)
        
        return predictions, boundary_probs
    
    def segment_phonemes(self, ipa_text, threshold=0.3):
        """Сегментация фонем"""
        predictions, probs = self.predict_boundaries(ipa_text, threshold)
        
        # Токенизация оригинального текста
        tokens = self.tokenizer._tokenize_ipa(ipa_text)
        
        # Построение сегментированной строки
        result_tokens = []
        for i, token in enumerate(tokens):
            result_tokens.append(token)
            if i < len(predictions) - 1 and predictions[i] == 1:
                result_tokens.append(' ')
        
        # Очистка результата
        segmented_text = ''.join(result_tokens)
        segmented_text = re.sub(r'\s+', ' ', segmented_text).strip()
        
        return segmented_text
    
    def _rule_based_segment(self, ipa_text):
        """Rule-based сегментация как fallback"""
        clean_ipa = ipa_text.replace(' ', '').replace('<space>', '')
        tokens = self.tokenizer._tokenize_ipa(clean_ipa)
        
        if len(tokens) <= 3:
            return clean_ipa
        
        result = []
        vowels = ['a', 'i', 'u', 'e', 'o', 'ɨ', 'ɯ']
        nasals = ['n', 'm', 'ŋ', 'ɴ']
        
        for i, token in enumerate(tokens):
            result.append(token)
            if i < len(tokens) - 1:
                # Правила японской фонологии
                if (token in nasals and 
                    tokens[i+1][0] not in vowels and
                    i < len(tokens) - 2):
                    result.append(' ')
                elif 'ː' in token and i > 0:
                    result.append(' ')
                elif (i > 0 and (i + 1) % 3 == 0 and i < len(tokens) - 2):
                    result.append(' ')
        
        segmented = ''.join(result)
        return re.sub(r'\s+', ' ', segmented).strip()

class ModelEvaluator:
    """Класс для комплексной оценки качества модели"""
    
    def __init__(self, segmenter):
        self.segmenter = segmenter
    
    def evaluate_on_data(self, df, sample_size=1000):
        """Оценка модели на данных"""
        print("\n=== ОЦЕНКА КАЧЕСТВА МОДЕЛИ ===")
        
        # Берем случайную выборку
        sample_df = df.sample(min(sample_size, len(df)), random_state=42)
        
        true_boundaries = []
        pred_boundaries = []
        space_stats = []
        detailed_results = []
        
        print("Вычисление метрик...")
        
        for _, row in sample_df.iterrows():
            ipa_text = row['ipa']
            true_split = row['split_ipa']
            
            # Предсказываем сегментацию
            pred_split = self.segmenter.segment_phonemes(ipa_text, self.segmenter.current_threshold)
            
            # Преобразуем в последовательности границ для сравнения
            true_seq = self._split_to_boundary_sequence(true_split)
            pred_seq = self._split_to_boundary_sequence(pred_split)
            
            # Обрезаем до минимальной длины
            min_len = min(len(true_seq), len(pred_seq))
            true_boundaries.extend(true_seq[:min_len])
            pred_boundaries.extend(pred_seq[:min_len])
            
            # Собираем статистику по пробелам
            true_spaces = true_split.count('<space>')
            pred_spaces = pred_split.count(' ')
            space_stats.append({
                'true_spaces': true_spaces,
                'pred_spaces': pred_spaces,
                'length': len(ipa_text.replace(' ', '').replace('<space>', ''))
            })
            
            # Сохраняем детальные результаты для анализа
            detailed_results.append({
                'ipa': ipa_text,
                'true_split': true_split,
                'pred_split': pred_split,
                'true_spaces': true_spaces,
                'pred_spaces': pred_spaces,
                'correct': true_spaces == pred_spaces and true_split.replace('<space>', ' ') == pred_split
            })
        
        # Вычисляем метрики
        accuracy = accuracy_score(true_boundaries, pred_boundaries)
        precision = precision_score(true_boundaries, pred_boundaries, zero_division=0)
        recall = recall_score(true_boundaries, pred_boundaries, zero_division=0)
        f1 = f1_score(true_boundaries, pred_boundaries, zero_division=0)
        
        # Статистика по пробелам
        avg_true_spaces = np.mean([s['true_spaces'] for s in space_stats])
        avg_pred_spaces = np.mean([s['pred_spaces'] for s in space_stats])
        avg_length = np.mean([s['length'] for s in space_stats])
        
        # Точность по количеству пробелов
        space_accuracy = np.mean([1 if s['true_spaces'] == s['pred_spaces'] else 0 for s in space_stats])
        
        print("\n--- ОБЩИЕ МЕТРИКИ ---")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Space Count Accuracy: {space_accuracy:.4f}")
        
        print("\n--- СТАТИСТИКА ПРОБЕЛОВ ---")
        print(f"Средняя длина последовательности: {avg_length:.2f}")
        print(f"Среднее количество пробелов (истина): {avg_true_spaces:.2f}")
        print(f"Среднее количество пробелов (предсказание): {avg_pred_spaces:.2f}")
        print(f"Разница: {abs(avg_true_spaces - avg_pred_spaces):.2f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'space_accuracy': space_accuracy,
            'true_spaces': avg_true_spaces,
            'pred_spaces': avg_pred_spaces,
            'detailed_results': detailed_results
        }
    
    def _split_to_boundary_sequence(self, text):
        """Преобразует сегментированный текст в последовательность меток границ"""
        # Заменяем <space> на обычные пробелы для унификации
        text = text.replace('<space>', ' ')
        clean_text = text.replace(' ', '')
        
        boundaries = []
        space_positions = []
        
        # Находим позиции пробелов
        pos = 0
        for char in text:
            if char == ' ':
                if pos > 0:  # Пробел после предыдущего символа
                    space_positions.append(pos - 1)
            else:
                pos += 1
        
        # Создаем последовательность меток
        for i in range(len(clean_text)):
            boundaries.append(1 if i in space_positions else 0)
        
        return boundaries
    
    def detailed_analysis(self, df, num_examples=20):
        """Детальный анализ примеров с разбивкой по типам ошибок"""
        print(f"\n--- ДЕТАЛЬНЫЙ АНАЛИЗ {num_examples} ПРИМЕРОВ ---")
        
        sample_df = df.sample(num_examples, random_state=42)
        
        error_types = {
            'missing_spaces': 0,
            'extra_spaces': 0,
            'position_errors': 0,
            'correct': 0
        }
        
        print("\nПримеры сегментации:")
        print("=" * 80)
        
        for idx, row in sample_df.iterrows():
            ipa_text = row['ipa']
            true_split = row['split_ipa']
            pred_split = self.segmenter.segment_phonemes(ipa_text, self.segmenter.current_threshold)
            
            true_spaces = true_split.count('<space>')
            pred_spaces = pred_split.count(' ')
            
            # Определяем тип ошибки
            if true_spaces == pred_spaces and true_split.replace('<space>', ' ') == pred_split:
                error_type = 'correct'
                error_types['correct'] += 1
            elif pred_spaces < true_spaces:
                error_type = 'missing_spaces'
                error_types['missing_spaces'] += 1
            elif pred_spaces > true_spaces:
                error_type = 'extra_spaces'
                error_types['extra_spaces'] += 1
            else:
                error_type = 'position_errors'
                error_types['position_errors'] += 1
            
            print(f"\nПример {idx}: {error_type.upper()}")
            print(f"IPA:      {ipa_text}")
            print(f"Истина:   {true_split}")
            print(f"Предсказ: {pred_split}")
            print(f"Пробелы:  истина={true_spaces}, предсказано={pred_spaces}")
        
        print("\n--- СТАТИСТИКА ОШИБОК ---")
        total = sum(error_types.values())
        for error_type, count in error_types.items():
            percentage = (count / total) * 100
            print(f"{error_type}: {count} ({percentage:.1f}%)")
        
        return error_types
    
    def evaluate_by_length(self, df, sample_size=1000):
        """Оценка качества в зависимости от длины последовательности"""
        print("\n--- АНАЛИЗ ПО ДЛИНЕ ПОСЛЕДОВАТЕЛЬНОСТИ ---")
        
        sample_df = df.sample(min(sample_size, len(df)), random_state=42)
        results_by_length = {}
        
        for _, row in sample_df.iterrows():
            ipa_text = row['ipa']
            true_split = row['split_ipa']
            pred_split = self.segmenter.segment_phonemes(ipa_text, self.segmenter.current_threshold)
            
            length = len(ipa_text.replace(' ', '').replace('<space>', ''))
            length_group = (length // 5) * 5  # Группируем по 5 символов
            
            if length_group not in results_by_length:
                results_by_length[length_group] = {'total': 0, 'correct': 0, 'spaces_diff': 0}
            
            results_by_length[length_group]['total'] += 1
            true_spaces = true_split.count('<space>')
            pred_spaces = pred_split.count(' ')
            
            if true_spaces == pred_spaces:
                results_by_length[length_group]['correct'] += 1
            
            results_by_length[length_group]['spaces_diff'] += abs(true_spaces - pred_spaces)
        
        # Выводим результаты
        print("Длина | Примеров | Точность% | Средн.ошибка")
        print("-" * 50)
        
        for length in sorted(results_by_length.keys()):
            stats = results_by_length[length]
            if stats['total'] > 0:
                accuracy = (stats['correct'] / stats['total']) * 100
                avg_error = stats['spaces_diff'] / stats['total']
                
                print(f"{length:5} | {stats['total']:8} | {accuracy:8.1f}% | {avg_error:10.2f}")
        
        return results_by_length

def optimize_threshold(segmenter, train_df, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5]):
    """Оптимизация порога предсказания на валидационных данных"""
    print("\n=== ОПТИМИЗАЦИЯ ПОРОГА ПРЕДСКАЗАНИЯ ===")
    
    best_threshold = 0.3
    best_f1 = 0
    
    evaluator = ModelEvaluator(segmenter)
    
    for threshold in thresholds:
        print(f"\nТестирование порога {threshold}:")
        
        # Временно меняем порог в сегментаторе
        original_threshold = segmenter.current_threshold
        segmenter.current_threshold = threshold
        
        # Оцениваем качество
        metrics = evaluator.evaluate_on_data(train_df.sample(500, random_state=42))
        
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_threshold = threshold
        
        # Восстанавливаем порог
        segmenter.current_threshold = original_threshold
    
    print(f"\nЛУЧШИЙ ПОРОГ: {best_threshold} (F1: {best_f1:.4f})")
    return best_threshold, best_f1

def test_specific_examples(segmenter, examples):
    """Тестирование на конкретных примерах"""
    print("\n=== ТЕСТИРОВАНИЕ НА КОНКРЕТНЫХ ПРИМЕРАХ ===")
    
    for i, example in enumerate(examples):
        ipa_text = example['ipa']
        true_split = example.get('true_split', 'N/A')
        
        predicted = segmenter.segment_phonemes(ipa_text, segmenter.current_threshold)
        
        print(f"\nПример {i+1}:")
        print(f"IPA:       {ipa_text}")
        print(f"Истина:    {true_split}")
        print(f"Предсказ.: {predicted}")
        
        if 'true_split' in example:
            true_spaces = true_split.count('<space>')
            pred_spaces = predicted.count(' ')
            print(f"Пробелы:   истина={true_spaces}, предсказано={pred_spaces}")

def main():
    """Основная функция для тестирования сохраненной модели"""
    
    # Загрузка данных
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('train.csv')
    
    print(f"Тренировочные данные: {len(train_df)} примеров")
    print(f"Тестовые данные: {len(test_df)} примеров")
    
    # Загружаем сохраненную модель
    model_path = 'ml_segmenter.pth'  # Укажите путь к вашей сохраненной модели
    
    try:
        segmenter = MLPhonemeSegmenter(model_path)
        
        # Создаем оценщик модели
        evaluator = ModelEvaluator(segmenter)
        
        # Оптимизируем порог предсказания
        best_threshold, best_f1 = optimize_threshold(segmenter, train_df)
        segmenter.current_threshold = best_threshold
        
        # Комплексная оценка качества
        print("\n=== КОМПЛЕКСНАЯ ОЦЕНКА КАЧЕСТВА ===")
        
        # 1. Основные метрики
        metrics = evaluator.evaluate_on_data(train_df, sample_size=1000)
        
        # 2. Детальный анализ ошибок
        error_stats = evaluator.detailed_analysis(train_df, num_examples=15)
        
        # 3. Анализ по длине последовательности
        length_analysis = evaluator.evaluate_by_length(train_df.sample(1000, random_state=42))
        
        # 4. Тестирование на различных типах последовательностей
        print("\n=== ТЕСТИРОВАНИЕ НА РАЗЛИЧНЫХ ТИПАХ ПОСЛЕДОВАТЕЛЬНОСТЕЙ ===")
        
        # Короткие последовательности
        short_examples = train_df[train_df['ipa'].str.len() <= 10].sample(3, random_state=42)
        print("\nКороткие последовательности (<=10 символов):")
        for _, row in short_examples.iterrows():
            ipa = row['ipa']
            predicted = segmenter.segment_phonemes(ipa)
            print(f"IPA: {ipa} -> {predicted}")
        
        # Длинные последовательности  
        long_examples = train_df[train_df['ipa'].str.len() > 20].sample(3, random_state=42)
        print("\nДлинные последовательности (>20 символов):")
        for _, row in long_examples.iterrows():
            ipa = row['ipa']
            predicted = segmenter.segment_phonemes(ipa)
            print(f"IPA: {ipa} -> {predicted}")
        
        # Сложные последовательности с диакритиками
        complex_examples = train_df[train_df['ipa'].str.contains('ː|ʲ|̃')].sample(3, random_state=42)
        print("\nСложные последовательности (с диакритиками):")
        for _, row in complex_examples.iterrows():
            ipa = row['ipa']
            predicted = segmenter.segment_phonemes(ipa)
            print(f"IPA: {ipa} -> {predicted}")
        
        # 5. Тестирование на конкретных сложных примерах
        difficult_examples = [
            {'ipa': 'ɕ ɨ ː ɕ ɨ ː ç i ɴ', 'true_split': 'ɕ ɨ ː ɕ ɨ ː <space> ç i ɴ'},
            {'ipa': 's e c i ɡ a h a ɾ a n o t a t a k a i', 'true_split': 's e c i <space> ɡ a <space> h a ɾ a <space> n o <space> t a t a k a i'},
            {'ipa': 'n a ɡ ɯ s a m e t a', 'true_split': 'n a ɡ ɯ s a m e <space> t a'},
            {'ipa': 'h o ː s o ː e ː s e ː', 'true_split': 'h o ː s o ː <space> e ː s e ː'},
            {'ipa': 'dʑ i t s ɨ j o ː ɕ o', 'true_split': 'dʑ i t s ɨ j o ː <space> ɕ o'}
        ]
        
        test_specific_examples(segmenter, difficult_examples)
        
        print("\n=== ТЕСТИРОВАНИЕ ЗАВЕРШЕНО ===")
        
    except Exception as e:
        print(f"Ошибка при загрузке модели: {e}")
        import traceback
        traceback.print_exc()
        
        print("Создаем новую модель для тестирования...")
        segmenter = MLPhonemeSegmenter()
        # Нужно построить словарь на основе данных
        segmenter.tokenizer.build_vocab(train_df['ipa'].values)
        print("Модель инициализирована, но не обучена. Качество будет низким.")

if __name__ == "__main__":
    main()
