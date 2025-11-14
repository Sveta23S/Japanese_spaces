import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from collections import Counter
import regex as re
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
        print("Топ-20 токенов:", counter.most_common(20))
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

class PhonemeBoundaryDataset(Dataset):
    """Датасет для предсказания границ фонем"""
    
    def __init__(self, df, tokenizer, max_length=128):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocess_data()
    
    def preprocess_data(self):
        """Создание данных с качественными псевдо-метками"""
        self.phoneme_sequences = []
        self.boundary_sequences = []
        
        print("Создание псевдо-меток...")
        boundary_stats = []
        
        for _, row in self.df.iterrows():
            ipa_text = row['ipa']
            phrase_text = row['phrase']
            split_phrase = row['split_phrase']
            
            # Кодируем IPA
            encoded = self.tokenizer.encode(ipa_text, self.max_length)
            
            # Создаем качественные псевдо-метки на основе лингвистических правил
            boundaries = self._create_enhanced_pseudo_labels(ipa_text, phrase_text, split_phrase)
            
            # Создаем последовательность границ
            boundary_seq = [0] * self.max_length
            min_len = min(len(boundaries), self.max_length)
            
            for i in range(min_len):
                boundary_seq[i] = boundaries[i]
            
            self.phoneme_sequences.append(encoded)
            self.boundary_sequences.append(boundary_seq)
            
            boundary_stats.append(sum(boundaries))
        
        avg_boundaries = np.mean(boundary_stats)
        print(f"Среднее количество границ на пример: {avg_boundaries:.2f}")
    
    def _create_enhanced_pseudo_labels(self, ipa_text, phrase_text, split_phrase):
        """Создание улучшенных псевдо-меток на основе лингвистических правил"""
        # Очищаем IPA от существующих пробелов
        clean_ipa = ipa_text.replace(' ', '').replace('<space>', '')
        tokens = self.tokenizer._tokenize_ipa(clean_ipa)
        
        if len(tokens) <= 3:
            return [0] * len(tokens)
        
        # Правила японской фонологии
        vowels = ['a', 'i', 'u', 'e', 'o', 'ɨ', 'ɯ']
        nasals = ['n', 'm', 'ŋ', 'ɴ']
        palatalized = ['ɕ', 'ʑ', 'tɕ', 'dʑ', 'ɾʲ']
        
        boundaries = [0] * len(tokens)
        
        # Анализируем split_phrase для лучшего понимания структуры
        phrase_words = split_phrase.split(' ')
        if len(phrase_words) > 1:
            # Используем структуру split_phrase для ориентира
            target_boundaries = max(1, len(phrase_words) - 1)
            current_boundaries = 0
            
            # Правило 1: Границы после носовых перед согласными
            for i in range(len(tokens) - 1):
                if (tokens[i] in nasals and 
                    self._is_consonant(tokens[i+1]) and
                    tokens[i+1] not in ['j', 'w'] and
                    current_boundaries < target_boundaries):
                    boundaries[i] = 1
                    current_boundaries += 1
            
            # Правило 2: Границы после долгих гласных
            for i in range(len(tokens)):
                if 'ː' in tokens[i] and i > 0 and current_boundaries < target_boundaries:
                    boundaries[i-1] = 1
                    current_boundaries += 1
            
            # Правило 3: Равномерное распределение оставшихся границ
            remaining = target_boundaries - current_boundaries
            if remaining > 0:
                step = max(1, len(tokens) // (remaining + 1))
                for i in range(step, len(tokens) - 2, step):
                    if current_boundaries < target_boundaries and not boundaries[i]:
                        boundaries[i] = 1
                        current_boundaries += 1
        else:
            # Fallback: базовые фонологические правила
            for i in range(len(tokens) - 1):
                # После носовых
                if tokens[i] in nasals and self._is_consonant(tokens[i+1]):
                    boundaries[i] = 1
                # После долгих гласных
                elif 'ː' in tokens[i] and i > 0:
                    boundaries[i-1] = 1
                # Через каждые 2-3 фонемы
                elif (i + 1) % 3 == 0 and i < len(tokens) - 2:
                    boundaries[i] = 1
        
        return boundaries
    
    def _is_consonant(self, token):
        """Проверяет, является ли токен согласным"""
        vowels = ['a', 'i', 'u', 'e', 'o', 'ɨ', 'ɯ']
        return (token[0] not in vowels and 
                token not in ['ː', 'ʲ', '̃', 'ˌ', 'ˈ'])
    
    def __len__(self):
        return len(self.phoneme_sequences)
    
    def __getitem__(self, idx):
        phonemes = torch.tensor(self.phoneme_sequences[idx], dtype=torch.long)
        boundaries = torch.tensor(self.boundary_sequences[idx], dtype=torch.long)
        attention_mask = (phonemes != self.tokenizer.vocab['<pad>'])
        
        return phonemes, boundaries, attention_mask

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

class FocalLoss(nn.Module):
    """Focal Loss для борьбы с дисбалансом классов"""
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss

        if self.reduction == 'mean':
            return torch.mean(focal_loss)
        elif self.reduction == 'sum':
            return torch.sum(focal_loss)
        else:
            return focal_loss

class ImprovedTrainer:
    """Улучшенный тренер с мониторингом метрик"""
    
    def __init__(self, model, device, boundary_ratio=0.1):
        self.model = model
        self.device = device
        
        self.optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=3, factor=0.5)
        
        # Используем Focal Loss
        self.criterion = FocalLoss(alpha=0.25, gamma=2)
    
    def train_epoch(self, dataloader, epoch):
        self.model.train()
        total_loss = 0
        all_predictions = []
        all_targets = []
        
        for batch_idx, (phonemes, boundaries, attention_mask) in enumerate(dataloader):
            phonemes = phonemes.to(self.device)
            boundaries = boundaries.to(self.device)
            attention_mask = attention_mask.to(self.device)
            
            self.optimizer.zero_grad()
            
            logits = self.model(phonemes, attention_mask)
            
            # Применяем mask только к значимым позициям
            active_loss = attention_mask.view(-1) == 1
            active_logits = logits.view(-1, 2)[active_loss]
            active_labels = boundaries.view(-1)[active_loss]
            
            if len(active_labels) > 0:
                loss = self.criterion(active_logits, active_labels)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                total_loss += loss.item()
                
                # Собираем предсказания для метрик
                with torch.no_grad():
                    _, predicted = torch.max(active_logits, 1)
                    all_predictions.extend(predicted.cpu().numpy())
                    all_targets.extend(active_labels.cpu().numpy())
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        # Вычисляем метрики
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        if len(all_targets) > 0:
            accuracy = np.mean(all_predictions == all_targets)
            precision = np.sum((all_predictions == 1) & (all_targets == 1)) / max(np.sum(all_predictions == 1), 1)
            recall = np.sum((all_predictions == 1) & (all_targets == 1)) / max(np.sum(all_targets == 1), 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        else:
            accuracy = precision = recall = f1 = 0
        
        avg_loss = total_loss / len(dataloader)
        return avg_loss, accuracy, precision, recall, f1
    
    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for phonemes, boundaries, attention_mask in dataloader:
                phonemes = phonemes.to(self.device)
                boundaries = boundaries.to(self.device)
                attention_mask = attention_mask.to(self.device)
                
                logits = self.model(phonemes, attention_mask)
                
                # Применяем mask
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, 2)[active_loss]
                active_labels = boundaries.view(-1)[active_loss]
                
                if len(active_labels) > 0:
                    loss = self.criterion(active_logits, active_labels)
                    total_loss += loss.item()
                    
                    _, predicted = torch.max(active_logits, 1)
                    all_predictions.extend(predicted.cpu().numpy())
                    all_targets.extend(active_labels.cpu().numpy())
        
        # Метрики
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        if len(all_targets) > 0:
            accuracy = np.mean(all_predictions == all_targets)
            precision = np.sum((all_predictions == 1) & (all_targets == 1)) / max(np.sum(all_predictions == 1), 1)
            recall = np.sum((all_predictions == 1) & (all_targets == 1)) / max(np.sum(all_targets == 1), 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        else:
            accuracy = precision = recall = f1 = 0
        
        avg_loss = total_loss / len(dataloader)
        return avg_loss, accuracy, precision, recall, f1

class MLPhonemeSegmenter:
    """ML-сегментатор с улучшенным подходом"""
    
    def __init__(self, model_path=None):
        self.tokenizer = ImprovedPhonemeTokenizer()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self.model = None
        
        if model_path:
            self.load_model(model_path)
    
    def prepare_data(self, df):
        """Подготовка данных"""
        print("Подготовка данных...")
        
        # Строим словарь
        self.tokenizer.build_vocab(df['ipa'].values)
        
        # Создаем датасет
        dataset = PhonemeBoundaryDataset(df, self.tokenizer)
        
        # Разделение на train/val
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        return train_dataset, val_dataset
    
    def initialize_model(self):
        """Инициализация модели"""
        vocab_size = len(self.tokenizer.vocab)
        self.model = CNNLSTMSegmenter(vocab_size)
        self.model.to(self.device)
    
    def train(self, df, epochs=30, batch_size=32):
        """Обучение модели"""
        train_dataset, val_dataset = self.prepare_data(df)
        self.initialize_model()
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        trainer = ImprovedTrainer(self.model, self.device)
        
        print("Начало обучения...")
        best_f1 = 0
        patience = 8
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss, train_acc, train_precision, train_recall, train_f1 = trainer.train_epoch(train_loader, epoch)
            val_loss, val_acc, val_precision, val_recall, val_f1 = trainer.validate(val_loader)
            
            trainer.scheduler.step(val_loss)
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}')
            print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}')
            print(f'  Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}')
            
            # Early stopping по F1 score
            if val_f1 > best_f1:
                best_f1 = val_f1
                self.save_model('ml_segmenter.pth')
                print(f'  -> Сохранена модель с F1: {val_f1:.4f}')
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping на эпохе {epoch+1}')
                    break
    
    def predict_boundaries(self, ipa_text, threshold=0.3):
        """Предсказание границ с улучшенной логикой"""
        if self.model is None:
            return self._rule_based_segment(ipa_text)
            
        self.model.eval()
        
        encoded = self.tokenizer.encode(ipa_text)
        phonemes_tensor = torch.tensor([encoded]).to(self.device)
        
        with torch.no_grad():
            logits = self.model(phonemes_tensor)
            probabilities = torch.softmax(logits, dim=-1)
            boundary_probs = probabilities[0, :, 1].cpu().numpy()
            
            # Динамический порог на основе распределения
            adjusted_threshold = self._adjust_threshold(boundary_probs, threshold)
            predictions = (boundary_probs > adjusted_threshold).astype(int)
        
        return predictions, boundary_probs
    
    def _adjust_threshold(self, probs, base_threshold):
        """Динамическая регулировка порога"""
        # Если много низких вероятностей, понижаем порог
        low_prob_count = np.sum(probs < 0.2)
        total_positions = len(probs)
        
        if low_prob_count / total_positions > 0.7:
            return max(base_threshold - 0.1, 0.1)
        else:
            return base_threshold
    
    def segment_phonemes(self, ipa_text, threshold=0.3):
        """Сегментация фонем с постобработкой"""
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
        
        # Постобработка для улучшения качества
        segmented_text = self._post_process(segmented_text, tokens, probs)
        
        return segmented_text
    
    def _post_process(self, text, original_tokens, boundary_probs):
        """Постобработка для улучшения сегментации"""
        segments = text.split(' ')
        
        # Если слишком мало пробелов, добавляем больше
        if len(segments) <= 1 and len(original_tokens) > 4:
            # Используем rule-based подход как fallback
            return self._rule_based_segment(''.join(original_tokens))
        
        # Если слишком много пробелов, объединяем короткие сегменты
        if len(segments) > len(original_tokens) // 2:
            new_segments = []
            i = 0
            while i < len(segments):
                if i < len(segments) - 1 and len(segments[i]) + len(segments[i+1]) <= 4:
                    new_segments.append(segments[i] + segments[i+1])
                    i += 2
                else:
                    new_segments.append(segments[i])
                    i += 1
            text = ' '.join(new_segments)
        
        return text
    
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
    
    def process_dataframe(self, df, output_column='split_ipa', threshold=0.3):
        """Обработка DataFrame"""
        results = []
        for idx, row in df.iterrows():
            if idx % 1000 == 0:
                print(f"Обработано {idx}/{len(df)}")
            
            try:
                ipa_text = row['ipa']
                segmented = self.segment_phonemes(ipa_text, threshold)
                results.append(segmented)
            except Exception as e:
                print(f"Ошибка при обработке: {e}")
                results.append(self._rule_based_segment(ipa_text))
        
        df[output_column] = results
        return df
    
    def save_model(self, path):
        """Сохранение модели"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'tokenizer_vocab': self.tokenizer.vocab,
            'tokenizer_reverse_vocab': self.tokenizer.reverse_vocab,
        }, path)
        print(f"Модель сохранена в {path}")
    
    def load_model(self, path):
        """Загрузка модели"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.tokenizer.vocab = checkpoint['tokenizer_vocab']
        self.tokenizer.reverse_vocab = checkpoint['tokenizer_reverse_vocab']
        
        self.initialize_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        print(f"Модель загружена из {path}")

def main():
    """Основная функция"""
    
    # Загрузка данных
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    
    print(f"Тренировочные данные: {len(train_df)} примеров")
    print(f"Тестовые данные: {len(test_df)} примеров")
    
    # Обучаем улучшенную ML модель
    print(f"\n=== Обучение улучшенной ML модели ===")
    segmenter = MLPhonemeSegmenter()
    
    try:
        # Используем все тренировочные данные
        segmenter.train(train_df, epochs=30, batch_size=32)
        
        # Тестируем на примерах из тренировочных данных
        print("\n=== Тестирование на тренировочных данных ===")
        test_samples = train_df.sample(min(10, len(train_df)))
        
        for _, row in test_samples.iterrows():
            ipa = row['ipa']
            expected = row.get('split_ipa', 'N/A')
            predicted = segmenter.segment_phonemes(ipa)
            
            expected_spaces = expected.count('<space>') if isinstance(expected, str) else 0
            predicted_spaces = predicted.count(' ')
            
            print(f"IPA: {ipa}")
            print(f"Expected: {expected} (spaces: {expected_spaces})")
            print(f"Predicted: {predicted} (spaces: {predicted_spaces})")
            print()
        
        # Обрабатываем тестовые данные
        print("Обработка тестовых данных...")
        test_result = segmenter.process_dataframe(test_df, threshold=0.3)
        
    except Exception as e:
        print(f"Ошибка обучения: {e}")
        import traceback
        traceback.print_exc()
        
        print("Используем rule-based подход...")
        segmenter = MLPhonemeSegmenter()
        test_result = segmenter.process_dataframe(test_df)
    
    # Сохранение результатов
    output_file = 'improved_ml_segmentation.csv'
    test_result[['id', 'split_ipa']].to_csv(output_file, index=False)
    print(f"Результаты сохранены в {output_file}")

if __name__ == "__main__":
    main()
