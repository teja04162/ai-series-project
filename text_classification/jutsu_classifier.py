import torch
import huggingface_hub
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification,
                          DataCollatorWithPadding,
                          TrainingArguments,
                          pipeline
                          )
import pandas as pd
from cleaner import Cleaner
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from datasets import Dataset
from training_utils import get_class_weights, compute_metrics  # Changed to absolute import
from custom_trainer import CustomTrainer  # Changed to absolute import
import gc

class JutsuClassifier():
    def __init__(self,
                 model_path,
                 data_path=None,
                 text_column_name='text',
                 label_column_name='jutsu',
                 model_name = "distilbert/distilbert-base-uncased",
                 test_size=0.2,
                 num_labels=3,
                 huggingface_token=None
                 ):
        
        self.model_path = model_path
        self.data_path = data_path
        self.text_column_name = text_column_name
        self.label_column_name = label_column_name
        self.model_name = model_name
        self.test_size = test_size
        self.num_labels = num_labels
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.huggingface_token = huggingface_token
        self.label_dict = None  # Ensure label_dict is always defined

        if self.huggingface_token is not None:
            huggingface_hub.login(self.huggingface_token)

        self.tokenizer = self.load_tokenizer()

        if not huggingface_hub.repo_exists(self.model_path):
            if data_path is None:
                raise ValueError("Data path must be provided if the model, since the model path does not exist.")
            
            train_data, test_data = self.load_data(self.data_path)
            train_data_df = train_data.to_pandas()
            test_data_df = test_data.to_pandas()

            all_data = pd.concat([train_data_df, test_data_df]).reset_index(drop=True)
            class_weights = get_class_weights(all_data)

            self.train_model(train_data, test_data, class_weights)

        self.model = self.load_model(self.model_path)

    # ...rest of your code unchanged, except in load_data:
    def load_data(self, data_path):
        df = pd.read_json(data_path,lines=True)
        df['jutsu_type_simplified'] = df['jutsu_type'].apply(self.simplify_jutsu)
        df['text'] = df['jutsu_name'] + ". " + df['jutsu_description']
        df[self.label_column_name] = df['jutsu_type_simplified']
        df = df[['text', self.label_column_name]]
        df = df.dropna()

        # Clean Text
        cleaner = Cleaner()
        df['text_cleaned'] = df[self.text_column_name].apply(cleaner.clean)

        # Encode Labels
        le = preprocessing.LabelEncoder()
        le.fit(df[self.label_column_name].tolist())

        label_dict = {index: label_name for index, label_name in enumerate(le.classes_.tolist())}
        self.label_dict = label_dict  # Now always set

        df['label'] = le.transform(df[self.label_column_name].tolist())

        # Train / Test Split
        test_size = self.test_size  # Use self.test_size
        df_train, df_test = train_test_split(df,
                                            test_size=test_size,
                                            stratify=df['label'],)
        
        # Convert Pandas to Hugging Face Dataset
        train_dataset = Dataset.from_pandas(df_train)
        test_dataset = Dataset.from_pandas(df_test)

        # Tokenize the dataset
        tokenize_train = train_dataset.map(lambda examples: self.preprocess_function(self.tokenizer, examples),batched=True)
        tokenize_test = test_dataset.map(lambda examples: self.preprocess_function(self.tokenizer, examples),batched=True)

        return tokenize_train, tokenize_test 