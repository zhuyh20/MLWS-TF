import pandas as pd
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import classification_report, accuracy_score

from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

from sklearn.preprocessing import LabelEncoder

from gensim.models import Word2Vec
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from nltk.tokenize import word_tokenize
from imblearn.over_sampling import SMOTE 
import nltk
import json

# 下载 punkt（如果尚未下载或需要更新）
#nltk.download('punkt', force=True)

#nltk.download('punkt_tab')
###########################################################################################################
"""
This part is our data processing and machine learning model for filtering IEEE data. 
Not involved in the MLWS-TF system.

"""
def get_nsfc_data(nsfc_data_path):
    nsfc_data = pd.read_excel(nsfc_data_path)
    nsfc_text = nsfc_data.loc[:,['Project Title',' Project Number',
                                ' Third-level disciplines',' Level 3 Code',
                                ' Chinese keywords',' Summary']]
    return nsfc_text


def nsfc_data_process(nsfc_text):# 步骤1：数据预处理
    print(nsfc_text)
    print(list(nsfc_text))
    for col in list(nsfc_text):
        nsfc_text[col]= nsfc_text[col].fillna('')
    # 填充缺失值
    nsfc_text[' Summary'] = nsfc_text[' Summary'].fillna('')
    nsfc_text[' Chinese keywords'] = nsfc_text[' Chinese keywords'].fillna('')
    nsfc_text.fillna('')

    # 拼接 'Project Title', 'Chinese keywords', 'Summary' 为一个字段
    nsfc_text['combined_text'] = nsfc_text['Project Title'] + ' ' + nsfc_text[' Chinese keywords'] + ' ' 
    + nsfc_text[' Summary']+ ' ' + nsfc_text[' Third-level disciplines']

def get_and_process_IEEE_data(IEEE_data_path):
    IEEE_df = pd.read_csv(IEEE_data_path,dtype=str)
    IEEE_df = IEEE_df.dropna(subset=['articl_number', 'title', 'abstract', 'publication_year','publication_title'])
    IEEE_data = IEEE_df.loc[:,['articl_number','title','abstract', 'publication_year','publication_title']]
    # 拼接所有文本特征为一个字段
    IEEE_data['combined_text'] = IEEE_data['title'] + ' ' + IEEE_data['abstract'] + ' ' 
    + IEEE_data['publication_title']
    # 处理 NaN 值
    IEEE_data = IEEE_data.dropna()
    IEEE_data = IEEE_data.reset_index(drop=True)
    return IEEE_data

def dataset_sampling(X,y):
    # 定义需要进行过采样的类别和目标数量
    sampling_strategy = {13: 10, 9: 10, 16: 10, 3: 10, 7: 10, 0: 10}
    ros = RandomOverSampler(random_state=42, sampling_strategy=sampling_strategy)
    # 重新采样训练集
    X_train_res, y_train_res = ros.fit_resample(X,y)
    return X_train_res, y_train_res




"""
This part is our keywords extraction using Word2Vec model.
"""

# 预处理文本
def word2vec_preprocess(text):
    if pd.isna(text):  # 检查是否为 NaN
        return []
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalpha() and word not in ENGLISH_STOP_WORDS]
    return tokens

def get_keywords_from_sample(model,processed_text, keywords_num):
    """
        根据每个样本的文本，使用 Word2Vec 模型筛选关键词。
    """
        # 计算每个文本中所有词的词向量均值（中心向量）
    word_vectors = np.array([model.wv[word] for word in processed_text if word in model.wv])
    if len(word_vectors) == 0:
        return []  # 如果没有任何词在模型中，则返回空
        
    # 计算每个词向量的平均值作为中心向量
    center_vector = np.mean(word_vectors, axis=0)
        
    # 计算每个词与中心向量的欧氏距离
    distances = {}
    for word in set(processed_text):  # 遍历每个唯一词汇
        if word in model.wv:
            distance = np.linalg.norm(model.wv[word] - center_vector)  # 计算词向量与中心向量的距离
            distances[word] = distance
        
    # 按照距离从大到小排序，选出前 N 个关键词
    sorted_keywords = sorted(distances.items(), key=lambda x: x[1], reverse=True)
    top_keywords = [word for word, dist in sorted_keywords[:keywords_num]]
    return top_keywords

    

def word_2_vec_apply(IEEE_data,keywords_num):
    IEEE_data['processed_text'] = IEEE_data['combined_text'].apply(word2vec_preprocess)

    # 使用Word2Vec训练模型
    model = Word2Vec(IEEE_data['processed_text'], vector_size=100, window=5, min_count=2, workers=4)

    # 提取每个分类的关键词
    classification_keywords = {}

    for classification in IEEE_data['classification'].unique():
        class_texts = IEEE_data[IEEE_data['classification'] == classification]['processed_text']
        words = [word for text in class_texts for word in text]
        word_freq = nltk.FreqDist(words)
        classification_keywords[classification] = word_freq.most_common(keywords_num)  # 获取前100个高频词

    # 为每个样本提取关键词
    IEEE_data['keywords'] = IEEE_data['processed_text'].apply(lambda x: get_keywords_from_sample(model, x, keywords_num))

    return IEEE_data




"""
This part is our 2 phases machine learning model in the MLWS-TF.
"""

def machine_field_filter(IEEE_data):
    non_robot = pd.read_excel(path + "all_projects_non_robot_eng.xlsx")
    non_robot['combined_text'] = non_robot[list(non_robot)[1]]  + ' ' + non_robot[list(non_robot)[3]]+ ' ' + non_robot[list(non_robot)[4]]
    robot = pd.read_excel(path + "all_projects_text_data_eng.xlsx")
    robot = robot.dropna()
    # 拼接 'Project Title', 'Chinese keywords', 'Summary' 为一个字段
    robot['combined_text'] = robot[list(robot)[1]]  + ' ' + robot[list(robot)[3]]+ ' ' + robot[list(robot)[5]] + "" + robot[list(robot)[6]]
    robot_train = robot.loc[:,[' Project Number','combined_text']]
    robot_train['label'] = 1
    non_robot_train = non_robot.loc[:,[' Project Number','combined_text']]
    non_robot_train['label'] = 0
    train_data = pd.concat([robot_train,non_robot_train],axis = 0)

    tfidf = TfidfVectorizer(max_features=10000)  # 你可以调整max_features的参数
    tfidf.fit_transform(robot_train['combined_text'])
    X = tfidf.transform(train_data['combined_text'])
    y = train_data['label']
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X, y) 


    model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric="logloss")
    model.fit(X_train, y_train)

    pred_X = tfidf.transform(IEEE_data['combined_text'])
    y_pred = model.predict(pred_X)
    IEEE_data['predicted_label'] = y_pred
    # 过滤预测标签为1的行
    IEEE_pred_1_df = IEEE_data[IEEE_data['predicted_label'] == 1]
    IEEE_pred_1_df.index = range(len(IEEE_pred_1_df))

    # 将过滤后的数据保存为新的CSV文件，不包含索引
    IEEE_pred_1_df.to_csv(path + 'filtered_data.csv', index=False)

    return IEEE_pred_1_df

def classification_label_encoder(nsfc_text):
    le = LabelEncoder()

    # 对类别标签进行编码
    nsfc_text['Encoded Level 3 Code'] = le.fit_transform(nsfc_text[' Level 3 Code'])

    # 创建一个字典来存储原始类别和编码后的对应关系
    label_mapping = dict(zip(nsfc_text['Encoded Level 3 Code'],nsfc_text[' Level 3 Code']))

    return label_mapping

def add_model_result(IEEE_data,y_pred,label_mapping):
    IEEE_data['class'] = y_pred
    code_list = []
    for i in range(len(IEEE_data)):
        class_id = IEEE_data['class'][i]
        class_code = label_mapping[class_id]
        code_list.append(class_code)
    IEEE_data['classification'] = code_list

def Theme_Modelling(IEEE_filtered_data,nsfc_text):
    # 步骤2：TF-IDF特征提取
    # 使用TfidfVectorizer提取文本特征

    label_mapping = classification_label_encoder(nsfc_text)

    tfidf = TfidfVectorizer(max_features=5000)  # 你可以调整max_features的参数

    # 先对训练集进行fit_transform
    X_train_tfidf = tfidf.fit_transform(nsfc_text['combined_text'])

    # 然后对预测集进行transform（使用相同的词汇表）
    pred_X = tfidf.transform(IEEE_filtered_data['combined_text'])

    # 经过模型对比，XGBoost的效果最好，所以使用完整的国自科项目文本来训练预测模型

    classifiers =  XGBClassifier(eval_metric='mlogloss', random_state=42)

    # 步骤3：将 Level 3 Code 作为标签
    y = nsfc_text['Encoded Level 3 Code']

    X,y = dataset_sampling(X_train_tfidf,y)

    classifiers.fit(X,y)
    
    y_pred = classifiers.predict(pred_X)

    add_model_result(IEEE_filtered_data,y_pred,label_mapping)

    print(IEEE_filtered_data['combined_text'].dtype)

"""
This part is our main function to caiculate the DVI indicators.
"""

def DoI_Calculation(per_time):
    period_list = []
    keyword_list = []
    DoI_list = []
    DoI_Rate_list = []
    df_word_dict = DF_dict[per_time]
    for word,row in tf_idf_in_years_new.iterrows():
        if word in df_word_dict.keys():
            period_list.append(per_time)
            keyword_list.append(word)
            if per_time == 0:
                avg_DoI = row.iloc[:8].mean()
                DoI_list.append(avg_DoI)
                avg_DoI_rate = growth_rate.loc[word,2002:2008].mean()
                DoI_Rate_list.append(avg_DoI_rate)
            elif per_time == 1:
                avg_DoI = row.iloc[8:16].mean()
                DoI_list.append(avg_DoI)
                avg_DoI_rate = growth_rate.loc[word,2010:2015].mean()
                DoI_Rate_list.append(avg_DoI_rate)
            elif per_time == 2:
                avg_DoI = row.iloc[16:23].mean()
                DoI_list.append(avg_DoI)
                avg_DoI_rate = growth_rate.loc[word,2016:2021].mean()
                DoI_Rate_list.append(avg_DoI_rate)
    df_cal = pd.DataFrame()         
    df_cal['time_period'] = period_list
    df_cal['keyword'] = keyword_list
    df_cal[f'keyword_DoI_avg_in_period'] = DoI_list
    df_cal[f'keyword_DoI_Rate_avg_in_period'] = DoI_Rate_list
    print("over")
    return df_cal

def DoI(df_signal):
    vectorizer = TfidfVectorizer(vocabulary=intersection_result)
    #  计算TF-IDF矩阵

    tfidf_matrix = vectorizer.fit_transform(df_signal['text'])
        
    # 获取所有的词汇和对应的TF-IDF值
    feature_names = vectorizer.get_feature_names_out()

    f_idf_in_years = pd.DataFrame()
    tf_idf_in_years['keywords'] = intersection_result

    for t in range(2001,2022,1):
        df_t = df_signal[df_signal['publication_year'] == t]
        df_t.index = range(len(df_t))
        

        #####计算时间t下的tfidf得分###########
        vectorizer = TfidfVectorizer(vocabulary=intersection_result)
        # 步骤 3: 计算TF-IDF矩阵 
        tfidf_matrix = vectorizer.fit_transform(df_t['text'])
        # 步骤 4: 获取所有的词汇和对应的TF-IDF值
        tf_idf_in_year_t = []

        for keyword in intersection_result:
            keyword_index = vectorizer.vocabulary_.get(keyword)
            keyword_column = tfidf_matrix.getcol(keyword_index)
            if keyword_column.nnz > 0:
                average_tfidf = keyword_column.data.mean()
            else:
                average_tfidf = 0.0
            tf_idf_in_year_t.append(average_tfidf)
        
        tf_idf_in_years[t] = tf_idf_in_year_t
    tf_idf_in_years_new = tf_idf_in_years.set_index('keywords')
    tf_idf_in_years_new.index.name = None

    #################################################DoD_ij增长率计算##########################################################
    # 计算增长率
    growth_rate = tf_idf_in_years_new.pct_change(axis=1)
    ### 将因为上一年数据为0导致增长 inf 替换为特定值（如列的最大值或阈值）：
    max_value = growth_rate[growth_rate != np.inf].max()
    growth_rate = growth_rate.replace(np.inf, max_value)
    # 要忽略的年份
    skip_years = [2001, 2009, 2017]
    # 去掉指定年份的增长率
    growth_rate = growth_rate.drop(columns=skip_years, errors='ignore')
    ########################################################################################################################
    growth_rate.fillna(0,inplace = True)

    tf_idf_in_years.fillna(0, inplace=True)
    growth_rate.fillna(0, inplace=True)
    tf_idf_in_years.to_csv(path+'DoI_of_Keywords_in_every_Year.csv', index=True)
    growth_rate.to_csv(path+'DoI_growth_of_Keywords_in_every_Year.csv', index=True)
    Keyword_Impact_Index_in_Period_0 = DoI_Calculation(0)
    Keyword_Impact_Index_in_Period_1 = DoI_Calculation(1)
    Keyword_Impact_Index_in_Period_2 = DoI_Calculation(2)
    merged_df = pd.concat([Keyword_Impact_Index_in_Period_0, 
                       Keyword_Impact_Index_in_Period_1, 
                       Keyword_Impact_Index_in_Period_2], axis=0)
    merged_df.to_csv(path+'DoIindecs_of_Keywords_in_ALL_Period.csv', index=False)

def DoD_Calculation(per_time):
    period_list = []
    keyword_list = []
    DoD_list = []
    DoD_Rate_list = []
    df_word_dict = DF_dict[per_time]
    for word,row in DoD_panal.iterrows():
        if word in df_word_dict.keys():
            period_list.append(per_time)
            keyword_list.append(word)
            if per_time == 0:
                avg_DoD = row.iloc[:8].mean()
                DoD_list.append(avg_DoD)
                avg_DoD_rate = growth_rate.loc[word,2002:2008].mean()
                DoD_Rate_list.append(avg_DoD_rate)
            elif per_time == 1:
                avg_DoD = row.iloc[8:16].mean()
                DoD_list.append(avg_DoD)
                avg_DoD_rate = growth_rate.loc[word,2009:2015].mean()
                DoD_Rate_list.append(avg_DoD_rate)
            elif per_time == 2:
                avg_DoD = row.iloc[16:23].mean()
                DoD_list.append(avg_DoD)
                avg_DoD_rate = growth_rate.loc[word,2016:2023].mean()
                DoD_Rate_list.append(avg_DoD_rate)
    df_cal = pd.DataFrame()         
    df_cal['time_period'] = period_list
    df_cal['keyword'] = keyword_list
    df_cal[f'keyword_DoD_avg_in_period'] = DoD_list
    df_cal[f'keyword_DoD_Rate_avg_in_period'] = DoD_Rate_list
    print("over")
    return df_cal

def DoD(df_signal):
    df_dict = {}
    for year in dict(df_signal['publication_year'].value_counts()).keys():
        paper_period = assign_time_period(year)
        df_dict[year] = copy.deepcopy(DF_dict[paper_period])
        for key in df_dict[year]:
            df_dict[year][key] = 0
    ##################################################字典被创建好了，下面开始计数##################################################

    for i in range(len(df_signal)):
        paper_year = df_signal['publication_year'][i]
        paper_period = assign_time_period(paper_year)
        words = df_signal['keywords'][i]        
        for word in words:
            if word in df_dict[paper_year].keys():
                df_dict[paper_year][word] += 1
    ##################################33df_dict

    #########################将字典转换为 DataFrame，orient='index' 以年份为列，从2001-2023依次排列################################
    df_panal_unsorted = pd.DataFrame.from_dict(df_dict, orient='index').T
    df_panal = pd.DataFrame()
    for i in range(2001,2022,1):
        df_panal[i] = df_panal_unsorted[i]
    #########################################################################################################################

    #############################################df_ij矩阵计算DoD_ij矩阵#######################################################
    w = 0.02
    DoD_panal = df_panal
    Paper_number_in_year_dict = dict(df_signal['publication_year'].value_counts())
    for index, row in df_panal.iterrows():
        #print(f"Keyword: {index}, Data: {row.values}")
        for year in list(df_panal):
            df_ij = df_panal.loc[index,year]
            Nj = Paper_number_in_year_dict[year]
            time_decay_weight = 1 - w * (2022.0 - year)
            DoD_ij = time_decay_weight * df_ij / Nj
            DoD_panal.loc[index,year] = DoD_ij
    #########################################################################################################################

    #################################################DoD_ij增长率计算##########################################################
    # 计算增长率
    growth_rate = DoD_panal.pct_change(axis=1)
    ### 将因为上一年数据为0导致增长 inf 替换为特定值（如列的最大值或阈值）：
    max_value = growth_rate[growth_rate != np.inf].max()
    growth_rate = growth_rate.replace(np.inf, max_value)

    DoD_panal.fillna(0, inplace=True)
    growth_rate.fillna(0, inplace=True)
    DoD_panal.to_csv(path+'DoD_of_Keywords_in_every_Year.csv', index=True)
    growth_rate.to_csv(path+'DoD_growth_of_Keywords_in_every_Year.csv', index=True)

    Keyword_Duffsion_Index_in_Period_0 = DoD_Calculation(0)
    Keyword_Duffsion_Index_in_Period_1 = DoD_Calculation(1)
    Keyword_Duffsion_Index_in_Period_2 = DoD_Calculation(2)

    merged_df = pd.concat([Keyword_Duffsion_Index_in_Period_0, Keyword_Duffsion_Index_in_Period_1, Keyword_Duffsion_Index_in_Period_2], axis=0)
    merged_df.to_csv(path+'DoDindecs_of_Keywords_in_ALL_Period.csv', index=False)

def DoV_Calculation(per_time):
    period_list = []
    keyword_list = []
    DoV_list = []
    DoV_Rate_list = []
    df_word_dict = DF_dict[per_time]
    for word,row in DoV_panal.iterrows():
        if word in df_word_dict.keys():
            period_list.append(per_time)
            keyword_list.append(word)
            if per_time == 0:
                avg_DoD = row.iloc[:8].mean()
                DoV_list.append(avg_DoD)
                avg_DoD_rate = growth_rate.loc[word,2001:2007].mean()
                DoV_Rate_list.append(avg_DoD_rate)
            elif per_time == 1:
                avg_DoD = row.iloc[8:16].mean()
                DoV_list.append(avg_DoD)
                avg_DoD_rate = growth_rate.loc[word,2008:2015].mean()
                DoV_Rate_list.append(avg_DoD_rate)
            elif per_time == 2:
                avg_DoD = row.iloc[16:23].mean()
                DoV_list.append(avg_DoD)
                avg_DoD_rate = growth_rate.loc[word,2016:2021].mean()
                DoV_Rate_list.append(avg_DoD_rate)
    df_cal = pd.DataFrame()         
    df_cal['time_period'] = period_list
    df_cal['keyword'] = keyword_list
    df_cal[f'keyword_DoV_avg_in_period'] = DoV_list
    df_cal[f'keyword_DoV_Rate_avg_in_period'] = DoV_Rate_list
    print("over")
    return df_cal

def DoV(df_signal):
    ###构造一个关键词与该年份所在阶段的关键词df统计一致的字典
    tf_dict = {}
    for year in dict(df_signal['publication_year'].value_counts()).keys():
        paper_period = assign_time_period(year)
        tf_dict[year] = copy.deepcopy(DF_dict[paper_period])
        for key in tf_dict[year]:
            tf_dict[year][key] = 0
    for i in range(len(df_signal)):
        paper_year = df_signal['publication_year'][i]
        keyword_dict = tf_dict[paper_year]
        processed_text = df_signal['processed_text'][i]
        for word in processed_text:
            if word in keyword_dict.keys():
                tf_dict[paper_year][word] += 1
        

    # 将字典转换为 DataFrame，orient='index' 以年份为列，从2001-2023依次排列
    df_panal_unsorted = pd.DataFrame.from_dict(tf_dict, orient='index').T
    df_panal = pd.DataFrame()
    for i in range(2001,2022,1):
        df_panal[i] = df_panal_unsorted[i]
    ###############################df_ij矩阵计算DoV_ij矩阵######################
    w = 0.02
    DoV_panal = df_panal
    dt_1 = dict(df_signal['publication_year'].value_counts())
    for index, row in df_panal.iterrows():
        #print(f"Keyword: {index}, Data: {row.values}")
        for year in list(df_panal):
            tf_ij = df_panal.loc[index,year]
            Nj = dt_1[year]
            time_decay_weight = 1 - w * (2022.0 - year)
            DoV_ij = time_decay_weight * tf_ij / Nj
            DoV_panal.loc[index,year] = DoV_ij
    ###################################DoD_ij增长率计算########################
    # 计算增长率
    growth_rate = DoV_panal.pct_change(axis=1)
    # 要忽略的年份
    #skip_years = [2001, 2009, 2017]
    # 去掉指定年份的增长率
    #growth_rate = growth_rate.drop(columns=skip_years, errors='ignore')
    ##########################################################################
    ### 将因为上一年数据为0导致增长 inf 替换为特定值（如列的最大值或阈值）：
    max_value = growth_rate[growth_rate != np.inf].max()
    growth_rate = growth_rate.replace(np.inf, max_value)
    growth_rate.fillna(0,inplace = True)


    Keyword_Visibility_Index_in_Period_0 = DoV_Calculation(0)
    Keyword_Visibility_Index_in_Period_1 = DoV_Calculation(1)
    Keyword_Visibility_Index_in_Period_2 = DoV_Calculation(2)
    merged_df = pd.concat([Keyword_Visibility_Index_in_Period_0, Keyword_Visibility_Index_in_Period_1, Keyword_Visibility_Index_in_Period_2], axis=0)
    merged_df.to_csv(path+'DoVindecs_of_Keywords_in_ALL_Period.csv', index=False)


"""
This part is our main function to detect weak signals by the DVI indicators.
"""

def DoD_lassify_signal(row, avg_median, rate_median):
    if row['keyword_DoD_avg_in_period'] <= avg_median and row['keyword_DoD_Rate_avg_in_period'] >= rate_median:
        return 'weak signal'
    elif row['keyword_DoD_avg_in_period'] >= avg_median and row['keyword_DoD_Rate_avg_in_period'] >= rate_median:
        return 'stronge signal'
    elif row['keyword_DoD_avg_in_period'] <= avg_median and row['keyword_DoD_Rate_avg_in_period'] <= rate_median:
        return 'latent signal'
    elif row['keyword_DoD_avg_in_period'] >= avg_median and row['keyword_DoD_Rate_avg_in_period'] <= rate_median:
        return 'good signal'
    else:
        return '未分类'  # 以防特殊情况

 def DoD_Signal_classfication(df):
    # 计算两列的中位数
    avg_median = df['keyword_DoD_avg_in_period'].median()
    rate_median = df['keyword_DoD_Rate_avg_in_period'].median()
    # 应用分类函数
    df['signal_type'] = df.apply(lambda row: classify_signal(row, avg_median, rate_median), axis=1)
    # 查看结果
    return df       

def DoD_Signals(merged_df):
    DoD_indeces_in_Period_0 = merged_df[merged_df['time_period'] == 0]
    DoD_indeces_in_Period_0.index = range(len(DoD_indeces_in_Period_0))

    DoD_indeces_in_Period_1 = merged_df[merged_df['time_period'] == 1]
    DoD_indeces_in_Period_1.index = range(len(DoD_indeces_in_Period_1))

    DoD_indeces_in_Period_2 = merged_df[merged_df['time_period'] == 2]
    DoD_indeces_in_Period_2.index = range(len(DoD_indeces_in_Period_2))

    DoD_indeces_in_Period_0 = DoD_Signal_classfication(DoD_indeces_in_Period_0)
    DoD_indeces_in_Period_1 = DoD_Signal_classfication(DoD_indeces_in_Period_1)
    DoD_indeces_in_Period_2 = DoD_Signal_classfication(DoD_indeces_in_Period_2)

# 定义信号分类函数
def DoI_classify_signal(row, avg_median, rate_median):
    if row['keyword_DoI_avg_in_period'] <= avg_median and row['keyword_DoI_Rate_avg_in_period'] >= rate_median:
        return 'weak signal'
    elif row['keyword_DoI_avg_in_period'] >= avg_median and row['keyword_DoI_Rate_avg_in_period'] > rate_median:
        return 'stronge signal'
    elif row['keyword_DoI_avg_in_period'] < avg_median and row['keyword_DoI_Rate_avg_in_period'] < rate_median:
        return 'latent signal'
    elif row['keyword_DoI_avg_in_period'] > avg_median and row['keyword_DoI_Rate_avg_in_period'] <= rate_median:
        return 'good signal'
    else:
        return '未分类'  # 以防特殊情况

def DoI_Signal_classfication(df):

    avg_median = df[f'keyword_DoI_avg_in_period'].quantile(0.5)
    rate_median = df[f'keyword_DoI_Rate_avg_in_period'].quantile(0.5)
    # 计算两列的中位数
    #avg_median = df['keyword_DoV_avg_in_period'].median()
    #rate_median = df['keyword_DoV_Rate_avg_in_period'].median()
    # 应用分类函数
    df['signal_type'] = df.apply(lambda row: classify_signal(row, avg_median, rate_median), axis=1)
    # 查看结果
    return df

def DoI_Signals(merged_df):
    DoI_indeces_in_Period_0 = merged_df[merged_df['time_period'] == 0]
    DoI_indeces_in_Period_0.index = range(len(DoI_indeces_in_Period_0))

    DoI_indeces_in_Period_1 = merged_df[merged_df['time_period'] == 1]
    DoI_indeces_in_Period_1.index = range(len(DoI_indeces_in_Period_1))

    DoI_indeces_in_Period_2 = merged_df[merged_df['time_period'] == 2]
    DoI_indeces_in_Period_2.index = range(len(DoI_indeces_in_Period_2))    

    DoI_indeces_in_Period_0 = DoI_Signal_classfication(DoI_indeces_in_Period_0)
    DoI_indeces_in_Period_1 = DoI_Signal_classfication(DoI_indeces_in_Period_1)
    DoI_indeces_in_Period_2 = DoI_Signal_classfication(DoI_indeces_in_Period_2)


def DoV_classify_signal(row, avg_median, rate_median):
    if row['keyword_DoV_avg_in_period'] <= avg_median and row['keyword_DoV_Rate_avg_in_period'] >= rate_median:
        return 'weak signal'
    elif row['keyword_DoV_avg_in_period'] >= avg_median and row['keyword_DoV_Rate_avg_in_period'] > rate_median:
        return 'stronge signal'
    elif row['keyword_DoV_avg_in_period'] < avg_median and row['keyword_DoV_Rate_avg_in_period'] < rate_median:
        return 'latent signal'
    elif row['keyword_DoV_avg_in_period'] > avg_median and row['keyword_DoV_Rate_avg_in_period'] <= rate_median:
        return 'good signal'
    else:
        return '未分类'  # 以防特殊情况

def DoV_Signal_classfication(df):

    avg_median = df[f'keyword_DoV_avg_in_period'].quantile(0.5)
    rate_median = df[f'keyword_DoV_Rate_avg_in_period'].quantile(0.5)
    # 计算两列的中位数
    #avg_median = df['keyword_DoV_avg_in_period'].median()
    #rate_median = df['keyword_DoV_Rate_avg_in_period'].median()
    # 应用分类函数
    df['signal_type'] = df.apply(lambda row: classify_signal(row, avg_median, rate_median), axis=1)
    # 查看结果
    return df

def DoV_Signals(merged_df):
    DoV_indeces_in_Period_0 = merged_df[merged_df['time_period'] == 0]
    DoV_indeces_in_Period_0.index = range(len(DoV_indeces_in_Period_0))

    DoV_indeces_in_Period_1 = merged_df[merged_df['time_period'] == 1]
    DoV_indeces_in_Period_1.index = range(len(DoV_indeces_in_Period_1))

    DoV_indeces_in_Period_2 = merged_df[merged_df['time_period'] == 2]
    DoV_indeces_in_Period_2.index = range(len(DoV_indeces_in_Period_2))


    DoV_indeces_in_Period_0 = DoV_Signal_classfication(DoV_indeces_in_Period_0)
    DoV_indeces_in_Period_1 = DoV_Signal_classfication(DoV_indeces_in_Period_1)
    DoV_indeces_in_Period_2 = DoV_Signal_classfication(DoV_indeces_in_Period_2)