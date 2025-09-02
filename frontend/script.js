document.addEventListener('DOMContentLoaded', () => {
    // --- Configuration & State Management ---
    const API_BASE_URL = 'http://127.0.0.1:8000';
    const state = {
        query: '',
        page: 1,
        limit: 25,
        sort: 'date_desc',
        totalPages: 1,
    };

    // --- DOM Element Cache ---
    const dom = {
        searchView: document.getElementById('search-view'),
        detailView: document.getElementById('detail-view'),
        searchForm: document.getElementById('search-form'),
        searchInput: document.getElementById('search-input'),
        sortSelect: document.getElementById('sort-select'),
        limitSelect: document.getElementById('limit-select'),
        loader: document.getElementById('loader'),
        resultsInfo: document.getElementById('results-info'),
        tableBody: document.getElementById('results-body'),
        paginationContainer: document.getElementById('pagination-container'),
        messageContainer: document.getElementById('message-container'),
        backButton: document.getElementById('back-button'),
        patentDetailsContainer: document.getElementById('patent-details'),
        chatbotContainer: document.getElementById('chatbot-container'),
        chatbotBody: document.getElementById('chatbot-body'),
        chatbotToggle: document.getElementById('chatbot-toggle'),
        chatMessages: document.getElementById('chat-messages'),
        chatInput: document.getElementById('chat-input'),
        chatSend: document.getElementById('chat-send'),
    };

    // --- Utility & Helper Functions ---
    const showLoader = (show) => dom.loader.classList.toggle('hidden', !show);
    const showMessage = (message, type = 'error') => {
        dom.messageContainer.textContent = message;
        dom.messageContainer.className = `message-${type}`;
        dom.messageContainer.classList.remove('hidden');
    };
    const hideMessage = () => dom.messageContainer.classList.add('hidden');
    const formatDate = (dateString) => dateString ? new Date(dateString).toLocaleDateString() : 'N/A';
    const highlightKeywords = (text, query) => {
        if (!query || !text) return text;
        const keywords = query.split(' ').filter(k => k.length > 2);
        const regex = new RegExp(keywords.join('|'), 'gi');
        return text.replace(regex, (match) => `<mark>${match}</mark>`);
    };

    // --- API Call Functions ---
    const api = {
        search: async () => {
            const url = `${API_BASE_URL}/search?query=${encodeURIComponent(state.query)}&limit=${state.limit}&page=${state.page}&sort=${state.sort}`;
            const response = await fetch(url);
            if (!response.ok) throw new Error((await response.json()).detail);
            return await response.json();
        },
        getPatentDetails: async (pubNo) => {
            const response = await fetch(`${API_BASE_URL}/patent/${pubNo}`);
            if (!response.ok) throw new Error((await response.json()).detail);
            return await response.json();
        },
        chat: async (question, patentId) => {
            const response = await fetch(`${API_BASE_URL}/chat`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, patent_id: patentId })
            });
            if (!response.ok) throw new Error((await response.json()).detail);
            return await response.json();
        }
    };

    // --- Render Functions ---
    const render = {
        table: (patents) => {
            dom.tableBody.innerHTML = '';
            if (!patents || patents.length === 0) {
                showMessage('No results found for this query.', 'info');
                return;
            }
            patents.forEach(patent => {
                const row = dom.tableBody.insertRow();
                row.dataset.pubNo = patent.publication_number;
                row.innerHTML = `
                    <td>${patent.publication_number}</td>
                    <td>${highlightKeywords(patent.title, state.query) || 'N/A'}</td>
                    <td>${formatDate(patent.publication_date)}</td>
                    <td>${patent.assignees?.join(', ') || 'N/A'}</td>
                    <td>${formatDate(patent.expiry_date)}</td>
                `;
            });
        },
        pagination: (data) => {
            const { total_results, page, limit, total_pages } = data;
            dom.paginationContainer.innerHTML = '';
            if (!total_pages || total_pages <= 1) {
                dom.resultsInfo.textContent = `Showing ${total_results} results.`;
                return;
            }
            dom.resultsInfo.textContent = `Showing ${ (page - 1) * limit + 1 }-${Math.min(page * limit, total_results)} of ${total_results} results.`;
            dom.paginationContainer.innerHTML = `
                <button id="prev-page" ${page === 1 ? 'disabled' : ''}>Previous</button>
                <span>Page ${page} of ${total_pages}</span>
                <button id="next-page" ${page === total_pages ? 'disabled' : ''}>Next</button>
            `;
        },
        patentDetail: (patent) => {
            dom.patentDetailsContainer.dataset.pubNo = patent.publication_number;
            dom.patentDetailsContainer.innerHTML = `
                <h2>${highlightKeywords(patent.title, state.query)}</h2>
                <p><strong>Publication Number:</strong> ${patent.publication_number}</p>
                <p><strong>Publication Date:</strong> ${formatDate(patent.publication_date)}</p>
                <p><strong>Estimated Expiry Date:</strong> ${formatDate(patent.expiry_date)}</p>
                <h3>Inventors</h3>
                <ul>${patent.inventors?.map(i => `<li>${i}</li>`).join('') || '<li>N/A</li>'}</ul>
                <h3>Assignees</h3>
                <ul>${patent.assignees?.map(a => `<li>${a}</li>`).join('') || '<li>N/A</li>'}</ul>
                <h3>Abstract</h3>
                <p>${highlightKeywords(patent.abstract, state.query)}</p>
                <h3>Claims</h3>
                <p>${highlightKeywords(patent.claims, state.query)}</p>
                <h3>Description (Excerpt)</h3>
                <p>${highlightKeywords(patent.description?.substring(0, 2000), state.query)}...</p>
            `;
            dom.searchView.classList.add('hidden');
            dom.detailView.classList.remove('hidden');
            dom.chatbotContainer.classList.remove('hidden');
        },
        chatMessage: (text, sender) => {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${sender}`;
            messageDiv.innerText = text; // Use innerText to correctly render newlines from the bot
            dom.chatMessages.appendChild(messageDiv);
            dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
        }
    };

    // --- Event Handlers & Control Flow ---
    const handleSearch = async () => {
        if (!state.query) return;
        showLoader(true);
        hideMessage();
        dom.tableBody.innerHTML = '';
        dom.paginationContainer.innerHTML = '';
        dom.resultsInfo.innerHTML = '';
        try {
            const data = await api.search();
            state.totalPages = data.total_pages;
            render.table(data.patents);
            render.pagination(data);
        } catch (error) {
            console.error('Search failed:', error);
            showMessage(`Search Error: ${error.message}`);
        } finally {
            showLoader(false);
        }
    };
    
    const handleSendMessage = async () => {
        const question = dom.chatInput.value.trim();
        const patentId = dom.patentDetailsContainer.dataset.pubNo;
        if (!question || !patentId) return;

        render.chatMessage(question, 'user');
        dom.chatInput.value = '';
        render.chatMessage('Thinking...', 'bot bot-loading');

        try {
            const data = await api.chat(question, patentId);
            document.querySelector('.bot-loading')?.remove();
            render.chatMessage(data.answer, 'bot');
        } catch (error) {
            console.error('Chatbot fetch error:', error);
            document.querySelector('.bot-loading')?.remove();
            render.chatMessage(`Sorry, I ran into an error: ${error.message}`, 'bot');
        }
    };
    
    const clearChat = () => {
        dom.chatMessages.innerHTML = `<div class="message bot">Hello! Ask me a question about the patent you are viewing.</div>`;
    };

    // --- Event Listener Setup ---
    dom.searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const newQuery = dom.searchInput.value.trim();
        if (newQuery) {
            state.query = newQuery;
            state.page = 1;
            handleSearch();
        }
    });

    [dom.sortSelect, dom.limitSelect].forEach(el => {
        el.addEventListener('change', () => {
            state.sort = dom.sortSelect.value;
            state.limit = parseInt(dom.limitSelect.value, 10);
            state.page = 1;
            handleSearch();
        });
    });

    dom.paginationContainer.addEventListener('click', (e) => {
        if (e.target.id === 'prev-page') state.page--;
        if (e.target.id === 'next-page') state.page++;
        handleSearch();
    });

    dom.tableBody.addEventListener('click', async (e) => {
        const row = e.target.closest('tr');
        if (!row || !row.dataset.pubNo) return;
        showLoader(true);
        try {
            const patent = await api.getPatentDetails(row.dataset.pubNo);
            render.patentDetail(patent);
        } catch (error) {
            showMessage(`Could not fetch patent details: ${error.message}`);
        } finally {
            showLoader(false);
        }
    });

    dom.backButton.addEventListener('click', () => {
        dom.detailView.classList.add('hidden');
        dom.searchView.classList.remove('hidden');
        dom.chatbotContainer.classList.add('hidden');
        clearChat(); // Clear chat history when going back
    });
    
    dom.chatSend.addEventListener('click', handleSendMessage);
    dom.chatInput.addEventListener('keypress', (e) => e.key === 'Enter' && handleSendMessage());
    dom.chatbotToggle.addEventListener('click', () => {
        const isHidden = dom.chatbotBody.style.display === 'none';
        dom.chatbotBody.style.display = isHidden ? 'flex' : 'none';
        dom.chatbotToggle.textContent = isHidden ? '-' : '+';
    });
});